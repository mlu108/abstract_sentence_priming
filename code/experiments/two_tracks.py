# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Two directions, each trained on one task and tested on the other. Plain sentences, no adjectives. Rank 1, one layer.

    python two_tracks.py --layer 6 --part A       PRIMING -> critical-word sequential DAS (swap between an active and a passive prime)
    python two_tracks.py --layer 6 --part B       WRITING -> POS-tag sequential DAS (no prime; PAS, ACT and the made-up order FAKE)
    python two_tracks.py --layer 6 --part cross   A tested on writing, B tested on priming, with controls

A: after the swap the next sentence must follow the other prime at two critical words: "is" after "The X" (vs transitive verbs) and a participle
   after "The X is" (vs object starts). Loss as in ../train.py: mean(share - share of the imitated run)^2 + JS on all other words. The prime's verb is left out.
B: add v from the subject's end on; loss = mean over ALL positions of -log P(gold tag) + W_LE * JS of the words within tags; |v| <= CAP * residual norm.
Primes differ in length, so the swap is by ROLE: The | N1 | verb phrase ("hurts" ~ "is hurt by") | the | N2 | period. Every token of a role gets the
donor role's mean value along the direction. Verbs are held out (steer.py): no form of a test verb is in any training sentence, word set or tag sum.
Test vectors have one common size: 1x, 2x, 4x the natural passive-active difference along A.
"""
import argparse, json, random, re, statistics as st, time
from collections import defaultdict
from pathlib import Path
import torch
from steer import BE_ANY, HERE, HOOK, NEUTRAL, Data, Steer, classify, js, load_hooked_transformer_model, lse, save
from seq_items import OTHER_PARTICIPLES
from structural_priming.act_pas_groups import TRANSITIVE_VERBS
from tagdas import GOLD, Tag
from tags import IX, lexicon, matrix
W_LE, CAP = 5., .5


class Two(Tag):
    def __init__(self, model, D, layer, dev, M):
        self.m, self.D, self.l, self.dev, self.src = model, D, layer, dev, {}
        self.M = M.to(dev); self.Mt = self.M.clone(); self.Mt[D.never_verbs] = 0; self.keep = self.Mt.sum(1) > 0
        f = lambda form: torch.stack([self.source(x, form)[2:].mean(0) for x in D.split["train"]]).mean(0)      # roles after the shared subject
        self.diff = f("PAS") - f("ACT")

    def roles(self, x, form):
        """token ids of the prime and the role of each token"""
        w = x[form].rstrip(".").split(); parts = [[w[0]], [w[1]], w[2:-2], [w[-2]], [w[-1]]]; ids, r = [], []
        assert (form == "ACT" and len(w) == 5) or (form == "PAS" and len(w) == 7), x[form]
        for k, p in enumerate(parts):
            for q in p: t = self.D.ids(q if not ids else " " + q); ids += t; r += [k] * len(t)
        return ids + self.D.ids("."), r + [5]

    @torch.no_grad()
    def source(self, x, form):
        """[6 roles, d]: mean activation per role, unpatched"""
        key = x[form]
        if key not in self.src:
            ids, r = self.roles(x, form); z = {}; r = torch.tensor(r)
            self.m.run_with_hooks(torch.tensor([ids], device=self.dev), return_type=None, stop_at_layer=self.l + 1, fwd_hooks=[(HOOK(self.l), lambda h, hook: z.__setitem__(0, h[0].clone()))])
            self.src[key] = torch.stack([z[0][(r == k).nonzero()[:, 0].to(self.dev)].mean(0) for k in range(6)])
        return self.src[key]

    def run(self, jobs, u=None, v=None):
        """jobs: [((item, form) or None, donor (item, form) or None, subject, words)]; returns log-probs at every word boundary, job index, position"""
        enc, where = [], []
        for i, (p, _, s, ws) in enumerate(jobs):
            a, r = self.roles(*p) if p else ([], []); q = a + self.D.ids((" " if p else "") + s); start = len(q) - 1
            for k, w in enumerate(ws): where.append((i, len(q) - 1, k)); q = q + self.D.ids(" " + w)
            enc.append((q, r, start))
        T = max(len(q) for q, _, _ in enc); x = torch.zeros(len(enc), T, dtype=torch.long, device=self.dev); m = torch.zeros(len(enc), T, 1, device=self.dev); hooks = []
        for i, (q, _, _) in enumerate(enc): x[i, :len(q)] = torch.tensor(q, device=self.dev)
        if u is not None:
            S = torch.zeros(len(enc), T, self.m.cfg.d_model, device=self.dev)
            for i, (_, r, _) in enumerate(enc): S[i, :len(r)] = self.source(*jobs[i][1])[r]; m[i, :len(r)] = 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m * ((S - h) @ u @ u.T))]
        if v is not None:
            for i, (_, _, a) in enumerate(enc): m[i, a:] = 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m * v)]
        h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=hooks); i, t, k = map(list, zip(*where))
        return torch.log_softmax(h[i, t].float(), -1), i, k


def critical(D, xs, unseen=False):
    """[(right ids, other ids)] for the two critical words, without the verbs of the primes xs"""
    own = set(D.one([x[k] for x in xs for k in ("s", "pp")])); C = D.C; more = lambda k: C[k] + (C[k + "_new"] if unseen else [])
    return [[[t for t in ids if t not in own] for ids in p] for p in ((C["is"], more("s")), (more("pp"), C["obj"]))]


def swap_run(T, trip, u):
    """trip: [(prime item, donor item, subject)]. -> log-probs [n, prime ACT/PAS, step, V], clean and swapped"""
    jobs = [((x, f), (z, o), s, ["is", "a"]) for x, z, s in trip for f, o in (("ACT", "PAS"), ("PAS", "ACT"))]
    with torch.no_grad(): c = T.run(jobs)[0]
    return c.view(len(trip), 2, 2, -1), T.run(jobs, u=u)[0].view(len(trip), 2, 2, -1)


share = lambda q, p: torch.sigmoid(lse(q, p[0]) - lse(q, p[1]))


def loss_A(T, U, trip):
    c, p = swap_run(T, trip, U / U.norm()); d, le = {(f, s): [] for f in (0, 1) for s in (0, 1)}, []
    for n, (x, z, _) in enumerate(trip):
        for s, w in enumerate(critical(T.D, (x, z))):
            for f in (0, 1): d[f, s].append(share(p[n, f, s], w) - share(c[n, 1 - f, s], w)); le.append(js(p[n, f, s], c[n, f, s], sorted({*w[0], *w[1], *T.D.never})))
    fit, le = sum(torch.stack(v).mean() ** 2 for v in d.values()) / 2, torch.stack(le).mean(); return fit + le, dict(fit=float(fit.detach()), js=float(le.detach()))


def loss_B(T, v, items, con):
    jobs = [(None, None, *T.target(y, con)) for y in items]
    with torch.no_grad(): clean = T.run(jobs)[0]
    lp, _, k = T.run(jobs, v=v); q = T.tags(lp, T.Mt); fit = -q[range(len(k)), [IX[GOLD[con][b]] for b in k]].clamp_min(1e-9).log().mean(); le = T.words_js(lp, clean)
    return fit + W_LE * le, dict(fit=float(fit.detach()), js=float(le.detach()))


def fit(params, step, val, project, iters):
    best, stale, keep, info = 1e9, 0, None, None; opt = torch.optim.Adam([params], lr=2e-2)
    for it in range(iters):
        if it % 20 == 0:
            with torch.no_grad(): v, o = val(params)
            if float(v) < best - 1e-5: best, stale, keep, info = float(v), 0, params.detach().clone(), dict(o, best_iter=it, val=float(v))
            else:
                stale += 1
                if stale >= 12: break
        opt.zero_grad(); step(params)[0].backward(); opt.step()
        with torch.no_grad(): project(params)
    return keep, dict(info, last_iter=it)


@torch.no_grad()
def test_swap(T, dirs, n_sub):
    """% of priming moved at the critical words, unseen verbs and subjects; and the probabilities themselves"""
    D, P, rng, rows = T.D, T.D.split["test"], random.Random(0), []
    for cond in ("same words", "other words"):
        trip = [(x, x if cond == "same words" else rng.choice([z for z in P if z["pp"] != x["pp"]]), s) for x in P for s in D.new_subj[:n_sub]]
        for nm, u in dirs.items():
            a = defaultdict(list)
            for b in range(0, len(trip), 32):
                c, p = swap_run(T, trip[b:b + 32], u)
                for n, (x, z, _) in enumerate(trip[b:b + 32]):
                    for s, w in enumerate(critical(D, (x, z), True)):
                        g = lambda q: float(share(q, w)); pr = lambda q: float(lse(q, w[0]).exp())
                        a[s].append((g(c[n, 1, s]) - g(c[n, 0, s]), (g(p[n, 1, s]) - g(c[n, 0, s]) + g(c[n, 1, s]) - g(p[n, 0, s])) / 2, pr(c[n, 0, s]), pr(c[n, 1, s]), pr(p[n, 0, s]), pr(p[n, 1, s])))
            for s, v in a.items(): m = [st.mean(z) for z in zip(*v)]; rows.append(dict(donor=cond, direction=nm, word=("is", "participle")[s], priming=m[0], moved=1 - m[1] / m[0], p_ACT_prime=m[2], p_PAS_prime=m[3], p_ACT_swapped=m[4], p_PAS_swapped=m[5]))
    return rows


@torch.no_grad()
def test_priming(S, V, n_sub):
    """Vector on the CONTEXT sentence only; next sentence untouched. log-odds and log-probability of the critical words."""
    D = S.D; prim = D.split["test"]; ctx = {"neutral": [(c, None) for c in NEUTRAL], "ACT": [(x["ACT"], x) for x in prim], "PAS": [(x["PAS"], x) for x in prim]}
    def score(kind, v=None, ablate=None):
        out = []
        for s, tail in enumerate(("", " is")):
            q, sp, xs = [], [], []
            for c, x in ctx[kind]:
                for t in D.new_subj[:n_sub]: q.append(D.ids(f"{c} {t}{tail}")); sp.append((len(D.ids(" ".join(c.split()[:2]))) - 1, len(D.ids(c)))); xs.append([x] if x else [])
            r = [(float(lse(l, w[0]) - lse(l, w[1])), float(lse(l, w[0]))) for b in range(0, len(q), 256) for l, y in zip(S.run(q[b:b + 256], v, sp[b:b + 256], ablate), xs[b:b + 256]) for w in [critical(D, y, True)[s]]]
            out.append([st.mean(z) for z in zip(*r)])
        return out
    base = {k: score(k) for k in ctx}; W = ("is", "participle"); rows = []
    add = lambda test, nm, s, a, b: rows.append(dict(test=test, vector=nm, word=W[s], change_log_odds=a, change_log_prob=b))
    for k in ("PAS", "ACT"): [add(f"real {k} prime", "none", s, *(base[k][s][j] - base["neutral"][s][j] for j in (0, 1))) for s in (0, 1)]
    for nm, v in V.items():
        o = score("neutral", v); [add("vector on neutral context", nm, s, *(o[s][j] - base["neutral"][s][j] for j in (0, 1))) for s in (0, 1)]
        if nm.endswith("4x") or "random" in nm:
            u = v / v.norm(); tx = [x[f] for x in prim for f in ("ACT", "PAS")]; c = (S.resid(tx, [len(D.ids(" ".join(t.split()[:2]))) - 1 for t in tx]) @ u).mean(); o = {k: score(k, ablate=(u, c)) for k in ("ACT", "PAS")}
            for s in (0, 1): add("direction removed: % change of priming", nm, s, *(100 * ((o["PAS"][s][j] - o["ACT"][s][j]) / (base["PAS"][s][j] - base["ACT"][s][j]) - 1) for j in (0, 1)))
    return rows


@torch.no_grad()
def sample(S, V, per, new, where, seed):
    """where = "sentence": v on the sentence being written (from the subject's end on); "context": v on a neutral context sentence only."""
    D = S.D; pps = sorted({x["pp"] for x in D.items} | set(OTHER_PARTICIPLES)); vs = sorted({x["s"] for x in D.items} | set(TRANSITIVE_VERBS)); anyp = re.compile(rf"\b{BE_ANY} (?:\w+ly )?(?:{'|'.join(pps)}|\w+ed)\b"); rows = []
    cond = {"none": (None, None), **{k: (v, None) for k, v in V.items()}}
    if where == "context": cond.update({"real PAS prime": (None, "PAS"), "real ACT prime": (None, "ACT")})
    for nm, (v, kind) in cond.items():
        rng = random.Random(seed); torch.manual_seed(seed); seqs, start, span = [], [], []
        for s in D.new_subj * per:
            c = "" if where == "sentence" else rng.choice(D.split["test"])[kind] if kind else rng.choice(NEUTRAL); a = D.ids(c) if c else []
            seqs.append(a + D.ids((" " if c else "") + s)); start.append(len(seqs[-1])); span.append((len(D.ids(" ".join(c.split()[:2]))) - 1, len(a)) if c else None)
        nll = torch.zeros(len(seqs))
        for _ in range(new):
            lp = S.run(seqs, v, span if where == "context" else [(a - 1, len(q)) for a, q in zip(start, seqs)]); base = S.run(seqs) if v is not None and where == "sentence" else lp
            nx = torch.multinomial(lp.exp(), 1)[:, 0]; nll -= base[torch.arange(len(seqs)), nx].cpu()
            for q, t in zip(seqs, nx.tolist()): q.append(t)
        for q, a, e in zip(seqs, start, nll.tolist()):
            t = D.tok.decode(q[a:]); rows.append(dict(where=where, vector=nm, kind=classify(t, pps, vs), any_passive=int(bool(anyp.search(t.lower()))), nll=e / new, text=(D.tok.decode(q[:a]) + "|" + t).replace("\n", " / ")))
    return rows


@torch.no_grad()
def tag_probs(T, V):
    D, Y, rows = T.D, T.D.split["test"], []
    for g in ("PAS", "ACT"):
        jobs = [(None, None, *T.target(dict(Y[n % len(Y)], subj=s), g)) for n, s in enumerate(D.new_subj * 3)]
        for nm, v in {"none": torch.zeros_like(T.diff), **V}.items():
            lp, _, k = T.run(jobs, v=v); q = T.tags(lp, T.M); rows += [dict(vector=nm, sentence=g, position=f"{b + 1} {GOLD[g][b]}", prob=float(q[[n for n, e in enumerate(k) if e == b], IX[GOLD[g][b]]].mean())) for b in range(len(GOLD[g]))]
    return rows


def tests(T):
    D = T.D; d = T.m.cfg.d_model
    for x in D.items:
        for f in ("ACT", "PAS"): ids, r = T.roles(x, f); assert ids == D.ids(x[f]) and sorted(set(r)) == list(range(6)) and r == sorted(r)
    assert not {x["pp"] for x in D.split["train"] + D.split["val"]} & {x["pp"] for x in D.split["test"]}
    x, z = D.split["test"][:2]; w = critical(D, (x, z), True); assert all(not set(a) & set(b) and a and b for a, b in w) and not set(D.one([x["pp"], z["pp"]])) & set(w[1][0])
    with torch.no_grad():
        c, p = swap_run(T, [(x, z, "The nun")], torch.zeros(d, 1, device=T.dev)); assert torch.allclose(c.exp(), p.exp(), atol=1e-4)
        S = Steer(T.m, D, T.l, T.dev); q = S.run([D.ids(f"{x['PAS']} The nun is")])[0]; assert torch.allclose(q.exp(), c[0, 1, 1].exp(), atol=1e-3)
    print("tests ok;", {k: len(v) for k, v in D.split.items()}, "sentence pairs")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, required=True); ap.add_argument("--part", choices=("A", "B", "cross"), required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}
    D.never_verbs = D.one(sorted(D.held)); T = Two(model, D, a.layer, dev, matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items]))); tests(T)
    S = Steer(model, D, a.layer, dev); out = HERE / "results_two_tracks" / (("smoke_" if a.smoke else "") + f"layer{a.layer}_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed); torch.manual_seed(a.seed); iters = 30 if a.smoke else 800; tr, va = D.split["train"], D.split["val"]
    R = float(S.resid([x[f] for x in tr for f in ("ACT", "PAS")], [1] * (2 * len(tr))).norm(dim=-1).mean())
    if a.part == "A":
        trip = lambda P, n: [(x, x, rng.choice(P)["subj"]) for x in rng.choices(P, k=n)]; val = trip(va, 32)
        U, info = fit(torch.randn(d, 1, device=dev).requires_grad_(), lambda U: loss_A(T, U, trip(tr, 12)), lambda U: loss_A(T, U, val), lambda U: None, iters)
        torch.save((U / U.norm()).cpu(), out / "A.pt"); json.dump(dict(vars(a), **info), open(out / "A.json", "w"), indent=1); print("A", info, f"{time.time() - t0:.0f}s"); return
    if a.part == "B":
        V, I = {}, {}; r = R / d ** .5
        for con in ("PAS", "ACT", "FAKE"):
            def cap(w): w.mul_(min(1., CAP * R / (r * float(w.norm()))))
            w, I[con] = fit((torch.randn(d, device=dev) * .05).requires_grad_(), lambda w: loss_B(T, r * w, rng.sample(tr, 24), con), lambda w: loss_B(T, r * w, va, con), cap, iters); V[con] = (r * w).cpu(); I[con]["size"] = float(V[con].norm()); print("B", con, I[con], f"{time.time() - t0:.0f}s", flush=True)
        torch.save(V, out / "B.pt"); json.dump(dict(vars(a), resid_norm=R, **I), open(out / "B.json", "w"), indent=1); return

    uA = torch.load(out / "A.pt").to(dev); B = {k: v.to(dev) for k, v in torch.load(out / "B.pt").items()}; n1 = float((uA.T @ T.diff).abs()); vA = uA[:, 0] * torch.sign(uA[:, 0] @ T.diff); unit = lambda z: z / z.norm()
    g = torch.Generator().manual_seed(a.seed); base = {"A": vA, "B": unit(B["PAS"]), "B-ACT": unit(B["ACT"]), "made-up": unit(B["FAKE"]), "mean diff": unit(T.diff), "random1": unit(torch.randn(d, generator=g)).to(dev), "random2": unit(torch.randn(d, generator=g)).to(dev)}
    V = {f"{k} {m}x": m * n1 * base[k] for k in ("A", "B") for m in (1, 2, 4)}; V.update({f"{k} 4x": 4 * n1 * base[k] for k in base if k not in ("A", "B")})
    sw = test_swap(T, {**{k: v[:, None] for k, v in base.items() if k not in ("random2", "B-ACT")}, "ceiling": torch.eye(d, device=dev)}, 1 if a.smoke else 5)
    tp = tag_probs(T, V); n = (1, 3) if a.smoke else (20, 14); wr = sample(S, V, *n, "sentence", a.seed); nx = sample(S, V, *n, "context", a.seed); pr = test_priming(S, V, 2 if a.smoke else 11)
    for nm, r in (("swap", sw), ("tag_probs", tp), ("writing", wr), ("next_sentence", nx), ("priming", pr)): save(out / f"{nm}.csv", r)
    names = list(base); C = {x: {y: float(base[x] @ base[y]) for y in names} for x in names}; json.dump(dict(vars(a), size_1x=n1, resid_norm=R, cosine=C, held_out=D.verbs), open(out / "cross.json", "w"), indent=1)
    print(f"\n=== layer {a.layer}: 1x = {n1:.1f} (residual norm {R:.0f}); cosine A-B {C['A']['B']:+.2f}, A-mean diff {C['A']['mean diff']:+.2f}, B-mean diff {C['B']['mean diff']:+.2f}, B-B_ACT {C['B']['B-ACT']:+.2f}, B-made-up {C['B']['made-up']:+.2f}, A-made-up {C['A']['made-up']:+.2f}")
    print("SWAP on the prime (A's own task): % of priming moved | probability after ACT prime -> swapped (PAS prime)")
    for r in sw: print(f"  {r['donor']:12}{r['word']:11}{r['direction']:10}{100 * r['moved']:5.0f}%   {r['p_ACT_prime']:.3f} -> {r['p_ACT_swapped']:.3f} ({r['p_PAS_prime']:.3f})")
    print("WRITING, vector on the sentence itself (B's own task, A's TEST): gold-tag probability in a passive, then % of samples"); Q = {(r["vector"], r["sentence"], r["position"]): r["prob"] for r in tp}; pc = lambda G, k: 100 * sum(r["kind"] == k for r in G) / len(G)
    def line(G, n): return f"passive+by {pc(G, 'passive+by'):3.0f}  passive {pc(G, 'passive'):3.0f}  active {pc(G, 'active'):3.0f}  made-up {pc(G, 'fake'):3.0f} | passive anywhere {100 * st.mean(r['any_passive'] for r in G):3.0f}"
    for n in ["none", *V]: G = [r for r in wr if r["vector"] == n]; print(f"  {n:13} is {Q[n, 'PAS', '1 BE']:.2f}  pp {Q[n, 'PAS', '2 VBN']:.2f}  by {Q[n, 'PAS', '3 by']:.2f} | {line(G, n)}  nll {st.mean(r['nll'] for r in G):.1f}  e.g. {G[0]['text'][:75]}")
    print("PRIMING, vector on a neutral context sentence only (A's own task, B's TEST): change in log-odds (log-prob) of the next sentence, then % of samples")
    H = {(r["test"], r["vector"], r["word"]): r for r in pr}; f = lambda t, n: "  ".join(f"{w} {H[t, n, w]['change_log_odds']:+.2f} ({H[t, n, w]['change_log_prob']:+.2f})" for w in ("is", "participle"))
    for n in ["none", "real PAS prime", "real ACT prime", *V]: G = [r for r in nx if r["vector"] == n]; k = f(n, "none") if n.startswith("real") else "" if n == "none" else f("vector on neutral context", n); print(f"  {n:15}{k:48} | {line(G, n)}")
    print("DIRECTION REMOVED from real primes: % change of priming, log-odds (log-prob)")
    for n in V:
        if n.endswith("4x"): print(f"  {n[:-3]:12}{f('direction removed: % change of priming', n)}")
    print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
