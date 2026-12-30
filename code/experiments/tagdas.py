# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Sequential DAS on part-of-speech tags: one rank-1 direction at ONE layer, one loss term per target position.

    python tagdas.py --layer 7 --mode swap|both|fake [--seed 42] [--smoke]

SWAP   prime (active / passive version, equal length) + a full target sentence (active or passive). Swap the direction u on the prime tokens.
       At every target position the TAG distribution must match the run that is imitated (the other prime, unpatched).
       loss = sum of KL(imitated || patched) / sum of KL(imitated || clean)   ->  1 = no effect, 0 = all priming moved
       Positions where the prime makes no difference add ~0 to both sums, so no position is weighted by hand.
STEER  (both, fake) no prime: add +v to the target from the subject's end on, v = K * u (u . mean passive-active difference), and raise the
       gold tag at each position; -v for the active target. Positions are weighted by how much a prime changes them.
       fake = the made-up order "The bird hurt is by the rabbit" takes the place of the passive: can the direction be bent to any order?
WORDS  W_LE * JS(patched, clean run with the patched tag distribution): words within a tag keep their relative probability.
Verbs are held out as in steer.py: their forms are removed from the tag sums in training.
"""
import argparse, json, random, statistics as st, time
from pathlib import Path
import torch
from steer import HERE, HOOK, Data, Steer, generate, priming, save, steering
import re
from seq_items import OTHER_PARTICIPLES, PRIMES, load_act_pas, parse_prime
from steer import BE_ANY, load_hooked_transformer_model
from tags import IX, TAGS, lexicon, matrix
K, W_STEER, W_LE = 4., .3, 5.
GOLD = {"PAS": ["BE", "VBN", "by", "DET", "NOUN"], "ACT": ["VBZ", "DET", "NOUN"], "FAKE": ["VBN", "BE", "by", "DET", "NOUN"]}


class Tag:
    def __init__(self, model, D, layer, dev, M):
        self.m, self.D, self.l, self.dev = model, D, layer, dev; pr = load_act_pas(str(PRIMES)); self.src = {}
        self.pairs = {k: [] for k in D.verbs}
        for p in pr.values():
            m = parse_prime(p); k = next((k for k, v in D.verbs.items() if m["pas2"] in v), None)
            x = dict(m, **{f: p[f].rstrip(".") + "." for f in ("ACT", "PAS")})
            if k and len(D.ids(x["ACT"])) == len(D.ids(x["PAS"])): self.pairs[k].append(x)
        self.M = M.to(dev); self.Mt = self.M.clone(); self.Mt[D.never_verbs] = 0; self.keep = self.Mt.sum(1) > 0
        act, pas = (torch.stack([self.source(x[f]).mean(0) for x in self.pairs["train"]]).mean(0) for f in ("ACT", "PAS")); self.diff = pas - act

    @torch.no_grad()
    def source(self, prime):
        if prime not in self.src:
            z = {}; self.m.run_with_hooks(torch.tensor([self.D.ids(prime)], device=self.dev), return_type=None, stop_at_layer=self.l + 1, fwd_hooks=[(HOOK(self.l), lambda h, hook: z.__setitem__(0, h[0].clone()))])
            self.src[prime] = z[0]
        return self.src[prime]

    def target(self, x, form):
        o = x["ACT"].rstrip(".").split()[-1]
        return x["subj"], {"PAS": f"is {x['pp']} by the {o}", "ACT": f"{x['s']} the {o}", "FAKE": f"{x['pp']} is by the {o}"}[form].split()

    def run(self, jobs, u=None, v=None):
        """jobs: [(prime or None, donor prime or None, subject, target words)] -> (log-probs [N, V], job index, position) at every word boundary.
        u: swap that direction from the donor on the prime. v = [vector per job]: added from the subject's end on."""
        enc, where = [], []
        for i, (p, _, s, ws) in enumerate(jobs):
            a = self.D.ids(p) if p else []; q = a + self.D.ids((" " if p else "") + s); start = len(q) - 1
            for k, w in enumerate(ws): where.append((i, len(q) - 1, k)); q = q + self.D.ids(" " + w)
            enc.append((q, len(a), start))
        T = max(len(q) for q, _, _ in enc); d = self.m.cfg.d_model; x = torch.zeros(len(enc), T, dtype=torch.long, device=self.dev)
        for i, (q, _, _) in enumerate(enc): x[i, :len(q)] = torch.tensor(q, device=self.dev)
        hooks = []
        if u is not None:
            S, m = torch.zeros(len(enc), T, d, device=self.dev), torch.zeros(len(enc), T, 1, device=self.dev)
            for i, (_, n, _) in enumerate(enc):
                z = self.source(jobs[i][1]); assert len(z) == n, "donor and prime differ in length"; S[i, :n], m[i, :n] = z, 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m * ((S - h) @ u @ u.T))]
        if v is not None:
            m2 = torch.zeros(len(enc), T, 1, device=self.dev)
            for i, (_, _, a) in enumerate(enc): m2[i, a:] = 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m2 * v[:, None])]
        h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=hooks); i, t, k = map(list, zip(*where))
        return torch.log_softmax(h[i, t].float(), -1), i, k

    def tags(self, lp, M):
        q = lp.exp() @ M; return q / q.sum(-1, keepdim=True)

    def words_js(self, lp, clean):
        """Word change that is not explained by the tag change (held-out verbs left out)."""
        p, c = lp.exp() * self.keep, clean.exp() * self.keep; p, c = p / p.sum(-1, keepdim=True), c / c.sum(-1, keepdim=True)
        r = (p @ self.Mt) / (c @ self.Mt).clamp_min(1e-9); c = c * (r @ self.Mt.T); c = c / c.sum(-1, keepdim=True); m = (p + c) / 2
        f = lambda a: (a * (a.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1)
        return ((f(p) + f(c)) / 2).mean()


def goal_of(twin, clean):
    """Tag distribution to reach: the imitated run's, but ADJ and ADV keep the share they have in the clean run. The active primes are padded
    with adjectives ("the very bad rabbit") to match the passive in length; repeating those is not structural priming."""
    a = [IX["ADJ"], IX["ADV"]]; g = twin.clone(); g[:, a] = 0
    g = g / g.sum(-1, keepdim=True) * (1 - clean[:, a].sum(-1, keepdim=True)); g[:, a] = clean[:, a]; return g


kl = lambda p, q: (p * (p.clamp_min(1e-9).log() - q.clamp_min(1e-9).log())).sum(-1)


def swap_jobs(T, pairs):
    """Per (prime pair, target item): both primes x both target forms. twin = index of the same target after the other prime."""
    jobs, twin = [], []
    for x, y in pairs:
        for g in ("PAS", "ACT"):
            for f, o in (("ACT", "PAS"), ("PAS", "ACT")): jobs.append((x[f], x[o], *T.target(y, g))); twin.append(len(jobs) if f == "ACT" else len(jobs) - 2)
    return jobs, twin


def loss_of(T, U, pairs, mode, w_pos):
    jobs, twin = swap_jobs(T, pairs); u = U / U.norm()
    with torch.no_grad():
        clean, i, k = T.run(jobs); at = {(a, b): n for n, (a, b) in enumerate(zip(i, k))}; tw = [at[twin[a], b] for a, b in zip(i, k)]; tc = T.tags(clean, T.Mt); goal = goal_of(tc[tw], tc)
    lp, _, _ = T.run(jobs, u=u); tp = T.tags(lp, T.Mt); sw = kl(goal, tp).sum() / kl(goal, tc).sum(); le = T.words_js(lp, clean); out = dict(swap=float(sw.detach()), words=float(le.detach())); loss = sw + W_LE * le
    if mode != "swap":
        v = K * (u @ (u.T @ T.diff)); up = "PAS" if mode == "both" else "FAKE"
        J = [(None, None, *T.target(y, g)) for _, y in pairs for g in (up, "ACT")]; sg = torch.tensor([1. if n % 2 == 0 else -1. for n in range(len(J))], device=T.dev)
        lp, i, k = T.run(J, v=sg[:, None] * v); tp = T.tags(lp, T.Mt); gold = [GOLD[up if a % 2 == 0 else "ACT"][b] for a, b in zip(i, k)]
        w = torch.tensor([w_pos["PAS" if a % 2 == 0 else "ACT"][b] for a, b in zip(i, k)], device=T.dev)
        s = -(w * tp[range(len(gold)), [IX[g] for g in gold]].clamp_min(1e-9).log()).sum() / w.sum(); loss = loss + W_STEER * s; out["steer"] = float(s.detach())
    return loss, out


@torch.no_grad()
def position_weights(T, pairs):
    jobs, twin = swap_jobs(T, pairs); lp, i, k = T.run(jobs); at = {z: n for n, z in enumerate(zip(i, k))}; q = T.tags(lp, T.Mt); d = kl(goal_of(q[[at[twin[a], b] for a, b in zip(i, k)]], q), q)
    out = {}
    for g, off in (("PAS", (0, 1)), ("ACT", (2, 3))):
        z = [st.mean(float(d[n]) for n, (a, b) in enumerate(zip(i, k)) if a % 4 in off and b == p) for p in range(len(GOLD[g]))]; out[g] = [x / sum(z) for x in z]
    return out


def train(T, mode, seed, iters):
    torch.manual_seed(seed); rng = random.Random(seed); U = torch.randn(T.m.cfg.d_model, 1, device=T.dev).requires_grad_(); opt = torch.optim.Adam([U], lr=2e-2)
    tr, va = T.D.split["train"], T.D.split["val"]; W = position_weights(T, [(rng.choice(T.pairs["train"]), rng.choice(tr)) for _ in range(24)])
    print("share of the priming signal per position:", {g: dict(zip(GOLD[g], (round(x, 2) for x in w))) for g, w in W.items()}, flush=True)
    val = [(rng.choice(T.pairs["val"]), rng.choice(va)) for _ in range(24)]; best, stale = 1e9, 0
    for it in range(iters):
        if it % 20 == 0:
            with torch.no_grad(): v, o = loss_of(T, U, val, mode, W)
            if float(v) < best - 1e-4: best, stale, keep, info = float(v), 0, (U / U.norm()).detach().clone(), dict(best_iter=it, val=float(v), **o)
            else:
                stale += 1
                if stale >= 12: break
        opt.zero_grad(); loss_of(T, U, [(rng.choice(T.pairs["train"]), rng.choice(tr)) for _ in range(12)], mode, W)[0].backward(); opt.step()
    return keep, dict(info, last_iter=it, weights=W)


@torch.no_grad()
def swap_test(T, dirs, n_tgt, seed):
    """Unseen prime and target verbs. Per position: priming signal (KL between tag distributions) and the share moved by the swap."""
    rng = random.Random(seed); P, D = T.pairs["test"], T.D; Y = rng.sample(D.split["test"], n_tgt); rows, con = [], []; n_of = lambda x: len(D.ids(x["ACT"]))
    don = {id(x): rng.choice([z for z in P if z["pas2"] != x["pas2"] and n_of(z) == n_of(x)] or [None]) for x in P}
    for cond in ("same words", "other words"):
        acc = {}
        for x in P:
            z = x if cond == "same words" else don[id(x)]
            if z is None: continue
            jobs, twin = swap_jobs(T, [(x, y) for y in Y]); jobs = [(p, z["PAS" if n % 2 == 0 else "ACT"], *r) for n, (p, _, *r) in enumerate(jobs)]; clean, i, k = T.run(jobs)
            at = {q: n for n, q in enumerate(zip(i, k))}; tw = [at[twin[a], b] for a, b in zip(i, k)]; tc = T.tags(clean, T.M); own = set(D.one([a[w] for a in (x, z) for w in ("act1", "pas2")]))
            C = {c: [t for t in ids if t not in own] for c, ids in (("is", D.C["is"]), ("s", D.C["s"] + D.C["s_new"]), ("pp", D.C["pp"] + D.C["pp_new"]), ("obj", D.C["obj"]), ("ing", D.C["ing"]))}
            for nm, u in dirs.items():
                lp = T.run(jobs, u=u)[0]; tp = T.tags(lp, T.M); goal = goal_of(tc[tw], tc); left, tot = kl(goal, tp), kl(goal, tc); js_ = float(T.words_js(lp, clean))
                acc.setdefault((nm, "all", "words JS"), []).append((js_, 1.))
                for n, (a, b) in enumerate(zip(i, k)): g = "PAS" if a % 4 < 2 else "ACT"; acc.setdefault((nm, g, f"{b + 1} {GOLD[g][b]}"), []).append((float(left[n]), float(tot[n])))
                for b, cn, pos, neg in ((0, "is|verbs", "is", "s"), (1, "pp|obj", "pp", "obj"), (1, "pp|ing", "pp", "ing")):
                    sh = lambda q: torch.sigmoid(torch.logsumexp(q[:, C[pos]], 1) - torch.logsumexp(q[:, C[neg]], 1))
                    r = [n for n, (a, e) in enumerate(zip(i, k)) if a % 4 < 2 and e == b]; s0, s1 = sh(clean[r]), sh(lp[r]); f = torch.tensor([i[n] % 4 for n in r], device=T.dev)
                    pr = s0[f == 1] - s0[f == 0]; af = ((s1[f == 1] - s0[f == 0]) + (s0[f == 1] - s1[f == 0])) / 2; acc.setdefault((nm, "share", cn), []).append((float(af.mean()), float(pr.mean())))
        rows += [dict(donor=cond, direction=a, target=g, what=w, left=st.mean(z[0] for z in v), signal=st.mean(z[1] for z in v), moved=1 - sum(z[0] for z in v) / sum(z[1] for z in v)) for (a, g, w), v in acc.items()]
    return rows


@torch.no_grad()
def tag_steer(T, V):
    """No prime: probability of the gold tag at each position, held-out verbs included."""
    sub = T.D.new_subj; Y = T.D.split["test"]; rows = []
    for g in ("PAS", "ACT", "FAKE"):
        jobs = [(None, None, *T.target(dict(Y[n % len(Y)], subj=s), g)) for n, s in enumerate(sub * 3)]
        for nm, v in {"none": torch.zeros_like(T.diff), **V}.items():
            lp, i, k = T.run(jobs, v=v.expand(len(jobs), -1)); q = T.tags(lp, T.M)
            rows += [dict(vector=nm, target=g, position=f"{b + 1} {GOLD[g][b]}", prob=float(q[[n for n, e in enumerate(k) if e == b], IX[GOLD[g][b]]].mean())) for b in range(len(GOLD[g]))]
    return rows


def tests(T):
    D = T.D; assert all(len(x) >= 5 for x in T.pairs.values()), {k: len(x) for k, x in T.pairs.items()}
    assert torch.allclose(T.M.sum(1), torch.ones(len(T.M), device=T.dev)); one = lambda w: T.M[D.ids(" " + w)[0]]
    for w, t in (("is", "BE"), ("by", "by"), ("the", "DET"), ("bitten", "VBN"), ("chasing", "VBG"), ("loves", "VBZ"), ("dog", "NOUN"), ("him", "PRON")): assert TAGS[int(one(w).argmax())] == t, (w, TAGS[int(one(w).argmax())])
    x, y = T.pairs["test"][0], D.split["test"][0]; jobs, twin = swap_jobs(T, [(x, y)]); d = T.m.cfg.d_model
    with torch.no_grad():
        c, i, k = T.run(jobs); zero = T.run(jobs, u=torch.zeros(d, 1, device=T.dev))[0]; assert torch.allclose(c.exp(), zero.exp(), atol=1e-4)
        for a in range(4): assert jobs[twin[a]][0] == jobs[a][1] and jobs[twin[a]][2:] == jobs[a][2:]
        q = T.tags(c, T.M); g = goal_of(q[[1, 0]], q[:2]); assert torch.allclose(g.sum(1), torch.ones(2, device=T.dev)) and torch.allclose(g[:, IX["ADJ"]], q[:2, IX["ADJ"]])
        assert float(T.words_js(c, c)) < 1e-5 and float(kl(T.tags(c, T.M), T.tags(c, T.M)).abs().max()) < 1e-4
        solo = T.run(jobs[3:4])[0]; assert torch.allclose(solo.exp(), c[[n for n, a in enumerate(i) if a == 3]].exp(), atol=1e-3)
    print("tests ok;", {k: len(x) for k, x in T.pairs.items()}, "prime pairs")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, required=True); ap.add_argument("--mode", choices=("swap", "both", "fake"), required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval()
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); D.never_verbs = D.one(sorted(D.held)); M = matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items]))
    T = Tag(model, D, a.layer, dev, M); tests(T); S = Steer(model, D, a.layer, dev); d = model.cfg.d_model
    u, info = train(T, a.mode, a.seed, 30 if a.smoke else 800); print(info, f"{time.time() - t0:.0f}s", flush=True)
    g = torch.Generator().manual_seed(a.seed); unit = lambda z: (z / z.norm()).reshape(-1, 1).to(dev); word = HERE.parent / f"probes/gpt2-small_group_steps12_rank1_layer{a.layer}_seed{a.seed}/U_layer{a.layer}_rank1_DAS_ACTPAS.npy"
    dirs = {"tags": u, "mean diff": unit(T.diff), "random": unit(torch.randn(d, generator=g))}
    if word.exists(): import numpy as np; dirs["words"] = unit(torch.tensor(np.load(word)).float())
    out = HERE / "results_tags" / (("smoke_" if a.smoke else "") + f"layer{a.layer}_{a.mode}_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True); torch.save({k: x.cpu() for k, x in dirs.items()}, out / "directions.pt")
    vec = {k: K * (x @ (x.T @ T.diff)) for k, x in dirs.items() if k in ("tags", "words")}; size = vec["tags"].norm()
    V = {"tags +": vec["tags"], "tags -": -vec["tags"], "tags +2x": 2 * vec["tags"], **({"words +": vec["words"]} if "words" in vec else {}), "mean diff": dirs["mean diff"][:, 0] * size, "random": dirs["random"][:, 0] * size}
    sw = swap_test(T, {**dirs, "ceiling": torch.eye(d, device=dev)}, 2 if a.smoke else 6, a.seed); ts = tag_steer(T, V); wd, bow = steering(S, V, None)
    gen = generate(S, V, 1 if a.smoke else 8, 4 if a.smoke else 14, a.seed); pr = priming(S, V, 2 if a.smoke else 8)
    pp = "|".join(sorted({x["pp"] for x in D.items} | set(OTHER_PARTICIPLES)))
    for r in gen: r["any_passive"] = int(bool(re.search(rf"\b{BE_ANY} (?:\w+ly )?(?:{pp}|\w+ed)\b", r["text"].split("|", 1)[1].lower())))
    for n, r in (("swap", sw), ("tag_steering", ts), ("word_steering", wd), ("bag_of_words", bow), ("generation", gen), ("priming", pr)): save(out / f"{n}.csv", r)
    cos = {f"{x}·{y}": abs(float((dirs[x] * dirs[y]).sum())) for x, y in (("tags", "mean diff"), ("tags", "words")) if y in dirs}
    json.dump(dict(vars(a), K=K, w_steer=W_STEER, w_le=W_LE, train=info, vector_size=float(size), abs_cosine=cos, held_out=D.verbs, seconds=round(time.time() - t0)), open(out / "info.json", "w"), indent=1)

    names = list(dirs) + ["ceiling"]; print(f"\n=== layer {a.layer}, {a.mode}; |cos| {', '.join(f'{k} {x:.2f}' for k, x in cos.items())}; steering vector size {size:.0f}")
    for c in ("same words", "other words"):
        X = {(r["direction"], r["target"], r["what"]): r for r in sw if r["donor"] == c}; print(f"SWAP, {c}: % of priming moved, unseen verbs\n{'':18}{'signal':>8}" + "".join(f"{n:>10}" for n in names))
        for g, w in dict.fromkeys((r["target"], r["what"]) for r in sw if r["target"] != "all"): print(f"{g + ' ' + w:18}{X['tags', g, w]['signal']:8.3f}" + "".join(f"{100 * X[n, g, w]['moved']:9.0f}%" for n in names))
        print(f"{'words JS':26}" + "".join(f"{X[n, 'all', 'words JS']['left']:10.4f}" for n in names))
    print("STEERING, no prime: probability of the gold tag\n" + " " * 14 + "".join(f"{n:>10}" for n in ["none", *V])); Q = {(r["vector"], r["target"], r["position"]): r["prob"] for r in ts}
    for g, p in dict.fromkeys((r["target"], r["position"]) for r in ts): print(f"{g + ' ' + p:14}" + "".join(f"{Q[n, g, p]:10.3f}" for n in ["none", *V]))
    print("GENERATION, % of samples"); kinds = ("passive+by", "passive", "active", "fake", "other")
    for n in ["none", *V]: G = [r for r in gen if r["vector"] == n]; print(f"  {n:10}" + "  ".join(f"{k} {100 * sum(r['kind'] == k for r in G) / len(G):3.0f}" for k in kinds) + f"  | passive anywhere {100 * st.mean(r['any_passive'] for r in G):3.0f}  nll {st.mean(r['nll'] for r in G):.2f}  e.g. {G[0]['text'][:80]}")
    Q = {(r["test"], r["context"], r["vector"], r["step"]): r["change"] for r in pr}; print("PRIMING of an untouched next sentence, log-odds (step 1 is|verbs, step 2 pp|obj,ing)")
    print("  real primes vs neutral: " + "; ".join(f"{k} " + " ".join(f"{Q['real prime', k, 'none', s]:+.2f}" for s in (1, 2)) for k in ("PAS prime", "ACT prime")))
    for t, k, c in (("add v to context", "neutral", 1), ("add v to context", "ACT prime", 1), ("remove direction from real primes", "PAS-ACT", 100)): print(f"  {t}, {k}{' (% change)' if c > 1 else ''}: " + "; ".join(f"{n} " + " ".join(f"{c * Q[t, k, n, s]:+.2f}" for s in (1, 2)) for n in V if c == 1 or n not in ("tags -", "tags +2x")))
    print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
