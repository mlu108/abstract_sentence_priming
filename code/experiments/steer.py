# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""One steering vector per construction at ONE layer: train it, then test steering and priming. Plan: ../PLAN_construction_vectors.pdf

    python steer.py --layer 6 --cap 0.5 [--seed 42] [--smoke]      python steer.py --test

The vector v is added to resid_pre of one layer, at every token from the end of the subject on. No prime in training.
  PAS   The bird | is | hurt | by        ACT  The bird | hurts | the
  FAKE  The bird | hurt | is | by        control: the passive's word classes in a wrong order, trained the same way
Loss: -log share of the right word class against its alternatives at each step + JS on all other words.
|v| <= cap * mean residual norm of that layer. Whole VERBS are held out: their forms are in no training sentence, word class or JS term.
"was/were/are" are never trained either. Other controls: mean PAS-ACT activation difference and random vectors, same size as v.
"""
import os, argparse, csv, json, random, re, statistics as st, sys, time
from pathlib import Path
import torch
CODE = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(CODE / "code"), str(CODE)]; HERE = Path(os.environ.get("H3_RUN") or CODE)      # H3_RUN: another folder for results_*, see setup_runs.py
RANK = int(os.environ.get("H3_RANK", 32))                                   # size of the PCA and random controls, must be the rank of the trained subspaces
from patching import HOOK, js                                                                       # noqa: E402
from seq_items import OBJECT_STARTS, OTHER_PARTICIPLES, PROGRESSIVES, ROOT, TARGETS, parse_prime     # noqa: E402
from structural_priming.act_pas import load_act_pas                                                  # noqa: E402
from structural_priming.act_pas_groups import TRANSITIVE_VERBS                                       # noqa: E402
from structural_priming.models import load_hooked_transformer_model                                  # noqa: E402

PREPS = "at in on to with from for of and into over".split()
NEUTRAL = [f"The {n} {v}." for n, v in zip("king queen farmer driver singer baker lawyer pilot guard writer judge clerk".split(),
           "sleeps smiles arrives laughs waits falls yawns sneezes travels works rests listens".split())]
BE_ANY = r"(?:is|was|are|were|be|been|being|gets|got)"


class Data:
    def __init__(self, tok, seed):
        self.tok = tok; pairs = load_act_pas(str(TARGETS)); self.items = []
        for i, p in pairs.items():
            m = parse_prime(p); w = p["PAS"].rstrip(".").split(); k = w.index("is")
            if w[k + 2] == "by": self.items.append(dict(subj=" ".join(w[:k]), s=m["act1"], pp=m["pas2"], PAS=p["PAS"].rstrip(".") + ".", ACT=p["ACT"].rstrip(".") + "."))
        verbs = sorted({x["pp"] for x in self.items}); random.Random(seed).shuffle(verbs)
        n = len(verbs); self.verbs = {"test": verbs[:n // 4], "val": verbs[n // 4:n // 4 + n // 8], "train": verbs[n // 4 + n // 8:]}
        self.split = {k: [x for x in self.items if x["pp"] in v] for k, v in self.verbs.items()}
        held = self.split["test"] + self.split["val"]; self.held = {w for x in held for w in (x["s"], x["pp"])}
        hp = {x["pp"] for x in self.split["test"]}; hs = {x["s"] for x in self.split["test"]}
        pp = [x["pp"] for x in self.items] + OTHER_PARTICIPLES; s = [x["s"] for x in self.items] + TRANSITIVE_VERBS
        dot = [tok(c, add_special_tokens=False)["input_ids"][0] for c in ".,"]
        self.C = {"is": self.one(["is"]), "by": self.one(["by"]), "obj": self.one(OBJECT_STARTS), "ing": self.one(PROGRESSIVES), "prep": self.one(PREPS) + dot,
                  "pp": self.one([w for w in pp if w not in self.held]), "s": self.one([w for w in s if w not in self.held]),
                  "pp_new": self.one(sorted(hp)), "s_new": self.one(sorted(hs)), "was": self.one(["was", "were", "are"])}
        self.never = sorted({*self.C["was"], *self.one(sorted(self.held))})             # left out of the JS term as well
        used = {x["subj"] for x in self.items}
        with open(ROOT / "patching_priming_data/schoonbaert_english_do_po_stims.csv") as f:
            self.new_subj = sorted({" ".join(r["DO"].split()[:2]) for r in csv.DictReader(f)} - used)

    def ids(self, t): return self.tok(t, add_special_tokens=False)["input_ids"]

    def one(self, words):
        out = []
        for w in words:
            t = self.ids(" " + w)
            if len(t) == 1 and t[0] not in out: out.append(t[0])
        return out

    def steps(self, con, subj, s, pp):
        """[(prefix, right class, alternative classes)]"""
        if con == "PAS": return [(subj, "is", ("s",)), (f"{subj} is", "pp", ("obj", "ing")), (f"{subj} is {pp}", "by", ("obj", "prep"))]
        if con == "ACT": return [(subj, "s", ("is",)), (f"{subj} {s}", "obj", ("by", "prep"))]
        return [(subj, "pp", ("is", "s")), (f"{subj} {pp}", "is", ("by", "obj", "prep")), (f"{subj} {pp} is", "by", ("pp", "obj", "ing"))]


class Steer:
    def __init__(self, model, D, layer, dev):
        self.m, self.D, self.l, self.dev = model, D, layer, dev

    def run(self, seqs, v=None, spans=None, ablate=None):
        """Next-token log-probs after each token list. v is added at positions span[0]..span[1]-1 (default: nowhere).
        ablate = (unit direction, value): the component along it is set to `value` in the span instead."""
        T = max(map(len, seqs)); x = torch.zeros(len(seqs), T, dtype=torch.long, device=self.dev); mask = torch.zeros(len(seqs), T, 1, device=self.dev)
        for i, q in enumerate(seqs):
            x[i, :len(q)] = torch.tensor(q, device=self.dev)
            if spans: mask[i, spans[i][0]:spans[i][1]] = 1
        def hook(h, hook):
            if ablate is not None: u, c = ablate; return h + mask * ((c - h @ u)[..., None] * u)
            return h + mask * v
        lg = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=[(HOOK(self.l), hook)] if v is not None or ablate is not None else [])
        return torch.log_softmax(lg[torch.arange(len(seqs)), torch.tensor([len(q) - 1 for q in seqs])].float(), -1)

    def prefix(self, texts, subjects, v=None):
        q = [self.D.ids(t) for t in texts]; return self.run(q, v, [(len(self.D.ids(s)) - 1, len(k)) for s, k in zip(subjects, q)])

    @torch.no_grad()
    def resid(self, texts, starts):
        """resid_pre at positions start.. of each text, concatenated."""
        out = []
        for t, s in zip(texts, starts):
            keep = {}; self.m.run_with_hooks(torch.tensor([self.D.ids(t)], device=self.dev), return_type=None, fwd_hooks=[(HOOK(self.l), lambda h, hook: keep.__setitem__(0, h[0].clone()))])
            out.append(keep[0][s:])
        return torch.cat(out).float()


def lse(lp, ids): return torch.logsumexp(lp[..., ids], -1)


def loss_of(S, con, items, v):
    D = S.D; steps = [(x, k, z) for x in items for k, z in enumerate(D.steps(con, x["subj"], x["s"], x["pp"]))]
    tx, sj = [z[0] for _, _, z in steps], [x["subj"] for x, _, _ in steps]
    with torch.no_grad(): base = S.prefix(tx, sj)
    lp = S.prefix(tx, sj, v); ce, le = [], []
    for i, (_, _, (_, good, bad)) in enumerate(steps):
        g, b = D.C[good], [t for c in bad for t in D.C[c]]
        ce.append(-torch.nn.functional.logsigmoid(lse(lp[i], g) - lse(lp[i], b))); le.append(js(lp[i], base[i], sorted({*g, *b, *D.never})))
    return torch.stack(ce).mean() + torch.stack(le).mean(), float(torch.stack(ce).mean()), float(torch.stack(le).mean())


def train(S, con, cap, R, seed, iters):
    torch.manual_seed(seed); rng = random.Random(seed); w = torch.randn(S.m.cfg.d_model, device=S.dev); w = (w / w.norm() * .05).requires_grad_()
    opt = torch.optim.Adam([w], lr=2e-3); best, stale, keep = 1e9, 0, None
    for it in range(iters):
        if it % 20 == 0:
            with torch.no_grad(): v, ce, le = loss_of(S, con, S.D.split["val"], R * w)
            if float(v) < best - 1e-4: best, stale, keep, info = float(v), 0, w.detach().clone(), dict(best_iter=it, val_ce=ce, val_js=le)
            else:
                stale += 1
                if stale >= 12: break
        opt.zero_grad(); loss_of(S, con, rng.sample(S.D.split["train"], min(24, len(S.D.split["train"]))), R * w)[0].backward(); opt.step()
        with torch.no_grad(): w.mul_(min(1., cap / float(w.norm())))
    return R * keep, dict(info, size=float(keep.norm()), last_iter=it)


@torch.no_grad()
def steering(S, V, base_rows):
    """Log-odds of the right class at each step, unseen subjects and verbs; change against no steering."""
    D, sub, test = S.D, S.D.new_subj, S.D.split["test"]; rows = []
    combo = [(s, test[i % len(test)]) for i, s in enumerate(sub * 2)]
    probes = {"PAS1 is|verbs": ([s for s, _ in combo], "is", ("s",)), "PAS1 was/were/are|verbs": ([s for s, _ in combo], "was", ("s",)),
              "PAS2 unseen pp|obj,ing": ([f"{s} is" for s, _ in combo], "pp_new", ("obj", "ing")), "PAS2 unseen pp|ing": ([f"{s} is" for s, _ in combo], "pp_new", ("ing",)),
              "PAS2 after was": ([f"{s} was" for s, _ in combo], "pp_new", ("obj", "ing")), "PAS2 after Xs were": ([f"{s}s were" for s, _ in combo], "pp_new", ("obj", "ing")),
              "PAS3 by|obj,prep": ([f"{s} is {x['pp']}" for s, x in combo], "by", ("obj", "prep")),
              "ACT1 unseen verbs|is": ([s for s, _ in combo], "s_new", ("is",)), "ACT2 obj|by,prep": ([f"{s} {x['s']}" for s, x in combo], "obj", ("by", "prep")),
              "FAKE1 unseen pp|is,verbs": ([s for s, _ in combo], "pp_new", ("is", "s")), "FAKE2 is|by,obj,prep": ([f"{s} {x['pp']}" for s, x in combo], "is", ("by", "obj", "prep")),
              "FAKE3 by|pp,obj,ing": ([f"{s} {x['pp']} is" for s, x in combo], "by", ("pp", "obj", "ing"))}
    pos = {"X": [s for s, _ in combo], "X is": [f"{s} is" for s, _ in combo], "X is hurt": [f"{s} is {x['pp']}" for s, x in combo]}
    sj = [s for s, _ in combo]; bow = []
    for nm, v in {"none": None, **V}.items():
        for p, (tx, good, bad) in probes.items():
            lp = S.prefix(tx, sj, v); rows.append(dict(vector=nm, probe=p, log_odds=float((lse(lp, D.C[good]) - lse(lp, [t for c in bad for t in D.C[c]])).mean())))
        for p, tx in pos.items():
            lp = S.prefix(tx, sj, v)
            for c in ("is", "pp_new", "by"): bow.append(dict(vector=nm, position=p, words=c, log_prob=float(lse(lp, D.C[c]).mean())))
    for R_, key in ((rows, "log_odds"), (bow, "log_prob")):
        ref = {tuple(v for k, v in r.items() if k not in ("vector", key)): r[key] for r in R_ if r["vector"] == "none"}
        for r in R_: r["change"] = r[key] - ref[tuple(v for k, v in r.items() if k not in ("vector", key, "change"))]
    return rows, bow


def classify(text, pps, vs):
    """text = what follows the subject."""
    t = text.strip().lower(); pp = r"(?:" + "|".join(map(re.escape, pps)) + r"|\w+ed)"
    obj = r"(?:" + "|".join(OBJECT_STARTS) + r")"
    if re.match(rf"{BE_ANY} (?:\w+ly )?{pp} by\b", t): return "passive+by"
    if re.match(rf"{BE_ANY} (?:\w+ly )?{pp}\b", t): return "passive"
    if re.match(rf"{pp} is by\b", t): return "fake"
    if re.match(rf"(?:{'|'.join(map(re.escape, vs))}|\w+ed) (?:\w+ )?{obj}\b", t): return "active"
    return "other"


@torch.no_grad()
def generate(S, V, per, new, seed):
    """Sampled continuations of 'The X' with v at every token from the subject's end on. nll: per token, unsteered model."""
    D = S.D; pps = sorted({x["pp"] for x in D.items} | set(OTHER_PARTICIPLES)); vs = sorted({x["s"] for x in D.items} | set(TRANSITIVE_VERBS)); rows = []
    for nm, v in {"none": None, **V}.items():
        torch.manual_seed(seed); by = {}
        for s in D.new_subj: by.setdefault(len(D.ids(s)), []).extend([D.ids(s)] * per)
        for n, seqs in by.items():
            seqs = [list(q) for q in seqs]; nll = torch.zeros(len(seqs))
            for _ in range(new):
                lp = S.run(seqs, v, [(n - 1, len(q)) for q in seqs]); base = lp if v is None else S.run(seqs)
                nx = torch.multinomial(lp.exp(), 1)[:, 0]; nll -= base[torch.arange(len(seqs)), nx].cpu()
                for q, t in zip(seqs, nx.tolist()): q.append(t)
            for q, e in zip(seqs, nll.tolist()):
                a, b = D.tok.decode(q[:n]), D.tok.decode(q[n:]); rows.append(dict(vector=nm, kind=classify(b, pps, vs), nll=e / new, text=(a + "|" + b).replace("\n", " / ")))
    return rows


@torch.no_grad()
def priming(S, V, n_sub):
    """v only on the context sentence (subject end .. period); the target 'The X' / 'The X is' is untouched."""
    D = S.D; prim = D.split["test"] + D.split["val"]; T = D.new_subj[:n_sub]
    ctx = {"neutral": [(c, None) for c in NEUTRAL], "ACT prime": [(x["ACT"], x) for x in prim], "PAS prime": [(x["PAS"], x) for x in prim]}
    def odds(kind, v=None, ablate=None):
        seqs, spans, own = {1: [], 2: []}, {1: [], 2: []}, []
        for c, x in ctx[kind]:
            n, a = len(D.ids(c)), len(D.ids(" ".join(c.split()[:2]))) - 1
            for t in T:
                own.append(set() if x is None else set(D.one([x["s"], x["pp"]])))
                for s, tail in ((1, ""), (2, " is")): seqs[s].append(D.ids(f"{c} {t}{tail}")); spans[s].append((a, n))
        out = {}
        for s, good, bad in ((1, "is", ("s", "s_new")), (2, "pp_all", ("obj", "ing"))):
            G = D.C["pp"] + D.C["pp_new"] if good == "pp_all" else D.C[good]; B = [t for c in bad for t in D.C[c]]; r = []
            for i in range(0, len(own), 256):
                lp = S.run(seqs[s][i:i + 256], v, spans[s][i:i + 256], ablate)
                for q, o in zip(lp, own[i:i + 256]): r.append(float(lse(q, [t for t in G if t not in o]) - lse(q, [t for t in B if t not in o])))
            out[s] = st.mean(r)
        return out
    base = {k: odds(k) for k in ctx}
    rows = [dict(test="real prime", context=k, vector="none", step=s, log_odds=base[k][s], change=base[k][s] - base["neutral"][s]) for k in ctx for s in (1, 2)]
    for nm, v in V.items():
        for k in ("neutral", "ACT prime"):
            o = odds(k, v); rows += [dict(test="add v to context", context=k, vector=nm, step=s, log_odds=o[s], change=o[s] - base[k][s]) for s in (1, 2)]
        u = v / v.norm(); tx = [x[f] for x in prim for f in ("ACT", "PAS")]
        c = (S.resid(tx, [len(D.ids(" ".join(t.split()[:2]))) - 1 for t in tx]) @ u).mean()
        o = {k: odds(k, ablate=(u, c)) for k in ("ACT prime", "PAS prime")}
        for s in (1, 2):                                       # priming = log-odds after passive minus after active primes
            g0, g1 = base["PAS prime"][s] - base["ACT prime"][s], o["PAS prime"][s] - o["ACT prime"][s]
            rows.append(dict(test="remove direction from real primes", context="PAS-ACT", vector=nm, step=s, log_odds=g1, change=g1 / g0 - 1))
    return rows


def save(path, rows):
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def tests(S):
    D = S.D; C = D.C; v = torch.randn(S.m.cfg.d_model, device=S.dev) * 3
    assert not {x["pp"] for x in D.split["train"]} & set(D.verbs["test"]) and all(len(x) >= 5 for x in D.split.values())
    trained = {t for k in ("is", "by", "obj", "ing", "prep", "pp", "s") for t in C[k]}
    assert not trained & (set(D.never) | set(C["pp_new"]) | set(C["s_new"])), "held-out word in a training class"
    for con in ("PAS", "ACT", "FAKE"):
        for _, g, b in D.steps(con, "The bird", "hurts", "hurt"): assert not set(C[g]) & {t for c in b for t in C[c]}, (con, g, b)
    assert len(C["pp_new"]) >= 5 and len(C["s_new"]) >= 3 and len(D.new_subj) >= 10, (len(C["pp_new"]), len(C["s_new"]), len(D.new_subj))
    with torch.no_grad():
        q = [D.ids("The bird is hurt by"), D.ids("The bird")]; a = S.run(q); z = S.run(q, v * 0, [(1, 5), (1, 2)])
        assert torch.allclose(a, z, atol=1e-3) and torch.allclose(a[1], S.run(q[1:])[0], atol=1e-3)          # zero vector, padding
        assert torch.allclose(S.run(q[:1], v, [(5, 5)])[0], a[0], atol=1e-3) and not torch.allclose(S.run(q[:1], v, [(1, 2)])[0], a[0], atol=1e-2)
    P, W = ["hurt", "bitten"], ["hurts"]
    for t, k in ((" is hurt by the dog", "passive+by"), (" was badly bitten.", "passive"), (" hurts the dog", "active"), (" hurt is by the", "fake"), (" is the best", "other"), (" is hurting him", "other")):
        assert classify(t, P, W) == k, (t, classify(t, P, W))
    print("tests ok:", {k: len(x) for k, x in D.split.items()}, "items;", {k: len(x) for k, x in C.items()}, "tokens;", len(D.new_subj), "new subjects")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--cap", type=float, default=.5)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--test", action="store_true"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval()
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); S = Steer(model, D, a.layer, dev); tests(S)
    if a.test: return
    tr = D.split["train"]; at = lambda f: S.resid([x[f] for x in tr], [len(D.ids(x["subj"])) for x in tr]); act, pas = at("ACT"), at("PAS")
    R = float(torch.cat([act, pas]).norm(dim=-1).mean()); V, info = {}, {}
    for con in ("PAS", "ACT", "FAKE"): V[con], info[con] = train(S, con, a.cap, R, a.seed, 40 if a.smoke else 800); print(con, info[con], f"{time.time() - t0:.0f}s", flush=True)
    size = float(V["PAS"].norm()); md = pas.mean(0) - act.mean(0); V["mean diff"] = md / md.norm() * size
    g = torch.Generator().manual_seed(a.seed)
    for k in range(2 if a.smoke else 10): r = torch.randn(len(md), generator=g).to(dev); V[f"random{k}"] = r / r.norm() * size
    out = HERE / "results" / (("smoke_" if a.smoke else "") + f"layer{a.layer}_cap{a.cap}_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in V.items()}, out / "vectors.pt")
    few = {k: v for k, v in V.items() if k not in {f"random{i}" for i in range(3, 10)}}
    rows, bow = steering(S, V, None); gen = generate(S, few, 1 if a.smoke else 8, 4 if a.smoke else 12, a.seed); pr = priming(S, few, 2 if a.smoke else 8)
    for n, r in (("steering", rows), ("bag_of_words", bow), ("generation", gen), ("priming", pr)): save(out / f"{n}.csv", r)
    cos = {f"{x}·{y}": float(torch.cosine_similarity(V[x], V[y], 0)) for x, y in (("PAS", "ACT"), ("PAS", "FAKE"), ("PAS", "mean diff"), ("ACT", "mean diff"))}
    json.dump(dict(vars(a), resid_norm=R, train=info, cosine=cos, held_out=D.verbs, seconds=round(time.time() - t0)), open(out / "info.json", "w"), indent=1)

    names = ["PAS", "ACT", "FAKE", "mean diff"]; rnd = lambda f: st.median(f(k) for k in V if k.startswith("random") and k in few)
    print(f"\n=== layer {a.layer}, cap {a.cap}, residual norm {R:.0f}; cosines " + ", ".join(f"{k} {x:+.2f}" for k, x in cos.items()))
    X = {(r["vector"], r["probe"]): r for r in rows}; hd = "".join(f"{n:>10}" for n in names) + f"{'random':>10}"
    print(f"change in log-odds, unseen subjects and verbs\n{'':27}{'unsteered':>10}{hd}")
    for p in dict.fromkeys(r["probe"] for r in rows): f = lambda n: X[n, p]["change"]; print(f"{p:27}{X['none', p]['log_odds']:10.2f}" + "".join(f"{f(n):+10.2f}" for n in names) + f"{rnd(f):+10.2f}")
    B = {(r["vector"], r["position"], r["words"]): r["change"] for r in bow}; print("bag of words: change in log-prob of is / unseen pp / by")
    for p in ("X", "X is", "X is hurt"): print(f"  after {p:10}" + "   ".join(f"{n} " + " ".join(f"{B[n, p, c]:+.1f}" for c in ("is", "pp_new", "by")) for n in names))
    print("free generation, % of samples"); kinds = ("passive+by", "passive", "active", "fake", "other")
    for n in ["none"] + list(few):
        G = [r for r in gen if r["vector"] == n]; print(f"  {n:10}" + "  ".join(f"{k} {100 * sum(r['kind'] == k for r in G) / len(G):3.0f}" for k in kinds) + f"  nll {st.mean(r['nll'] for r in G):.2f}   e.g. {G[0]['text'][:70]}")
    Q = {(r["test"], r["context"], r["vector"], r["step"]): r["change"] for r in pr}; print("priming of the next, unsteered sentence (log-odds: step 1 is|verbs, step 2 pp|obj,ing)")
    print("  real primes vs neutral: " + "; ".join(f"{k} " + " ".join(f"{Q['real prime', k, 'none', s]:+.2f}" for s in (1, 2)) for k in ("PAS prime", "ACT prime")))
    for t, k, sc in (("add v to context", "neutral", 1), ("add v to context", "ACT prime", 1), ("remove direction from real primes", "PAS-ACT", 100)):
        f = lambda n, s: sc * Q[t, k, n, s]; print(f"  {t}, {k}{' (% change in priming)' if sc > 1 else ''}: " + "; ".join(f"{n} {f(n, 1):+.2f} {f(n, 2):+.2f}" for n in names) + f"; random {rnd(lambda n: f(n, 1)):+.2f} {rnd(lambda n: f(n, 2)):+.2f}")
    print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
