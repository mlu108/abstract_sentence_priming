# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Hypothesis 3 with ALL LAYERS patched together (sweep.py and realall.py patch one layer at a time). Same data, items, donors and loss as there.

    python alllayers.py --mode saved                                 1. the per-layer subspaces of sweep.py, patched together; no training
    python alllayers.py --mode train --train natural --rank 32       2. one subspace per layer, all 12 trained jointly      [--smoke]

At every patched layer l the context's component in U_l is SET to a value from an unpatched run (five consecutive parts, first token left alone):
  swap  the donor's part means (the other structure)        -> % of priming moved
  same  the part means of ANOTHER sentence with the SAME structure -> % of priming lost; should be near 0, otherwise the patch does damage
  remove ("gentle") the part means over both structures     -> % of priming that disappears
Layer sets in saved mode: all 12, 3-7, and 6 alone (must reproduce results_sweep / results_realall).
Tests: classic items (P_N, Michaelov, Arnett et al. 2023), "AP" / "DP" / "GEN" = the held-out items of sweep.py, "... full" = all items (only fair for a
  subspace that never saw the construction: column seen); APown = our own ACT/PAS sentences; participle boost of real passives; real sentences of six structures.
"""
import argparse, csv, json, random, time
import torch
from steer import HERE, HOOK, Data, load_hooked_transformer_model, lse, save, RANK
from natural import SEG, W_LE, Nat, corpus, fold_of
from realsix import PAIRS, matched
from sentence_priming import content, stem, stimuli, text
from sweep import split
from tagdas import kl
from tags import lexicon, matrix
NARROW = [("AP", "DP"), ("AP", "GEN"), ("DP", "GEN"), ("AP", "DP", "GEN")]


class Patch:
    """contexts and runs with several layers patched"""
    def __init__(self, model, ids, dev): self.m, self.ids, self.dev, self.memo, self.nl = model, ids, dev, {}, model.cfg.n_layers

    @torch.no_grad()
    def ctx(self, q):
        """text or token ids -> (ids, part of each token, [layers, SEG + 1, d] part means, [layers, d] mean over tokens 1..)"""
        q = self.ids(q) if isinstance(q, str) else q; k = tuple(q)
        if k not in self.memo:
            n = len(q) - 1; r = [0] + [1 + t * SEG // n for t in range(n)]; assert len(set(r)) == SEG + 1, q; rt = torch.tensor(r, device=self.dev); z = {}
            self.m.run_with_hooks(torch.tensor([q], device=self.dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(self.nl)])
            z = torch.stack([z[l] for l in range(self.nl)]); self.memo[k] = (list(q), rt, torch.stack([z[:, rt == j].mean(1) for j in range(SEG + 1)], 1), z[:, 1:].mean(1))
        return self.memo[k]

    def logits(self, jobs, U=None):
        """jobs: [(ctx, values [layers, SEG + 1, d] or None, target ids)]; U: {layer: [d, k] or None = every dimension}"""
        T = max(len(c[0]) + len(t) for c, _, t in jobs); B = len(jobs); x = torch.zeros(B, T, dtype=torch.long, device=self.dev); hooks = []
        for i, (c, _, t) in enumerate(jobs): x[i, :len(c[0]) + len(t)] = torch.tensor(c[0] + t, device=self.dev)
        if U:
            m = torch.zeros(B, T, 1, device=self.dev); R = torch.zeros(B, T, dtype=torch.long, device=self.dev); V = torch.stack([v for _, v, _ in jobs]); b = torch.arange(B, device=self.dev)[:, None]
            for i, (c, _, _) in enumerate(jobs): n = len(c[0]); m[i, 1:n] = 1; R[i, :n] = c[1]
            def hook_for(l, u):
                def f(h, hook): e = V[b, l, R] - h; return h + m * (e if u is None else e @ u @ u.T)
                return f
            hooks = [(HOOK(l), hook_for(l, u)) for l, u in U.items()]
        return self.m.run_with_hooks(x, return_type="logits", fwd_hooks=hooks).float(), x

    @torch.no_grad()
    def score(self, jobs, U=None, last=False):
        """log P(target) per job, or (last) the log-probs after the target"""
        out = []
        for s in range(0, len(jobs), 192):
            J = jobs[s:s + 192]; h, x = self.logits(J, U); n = [len(c[0]) for c, _, _ in J]; e = [a + len(t) - 1 for a, (_, _, t) in zip(n, J)]
            if last: out.append(torch.log_softmax(h[range(len(J)), e], -1).cpu()); continue
            tm = torch.zeros(len(J), x.shape[1] - 1, device=self.dev)
            for i in range(len(J)): tm[i, n[i] - 1:e[i]] = 1
            out.append((torch.log_softmax(h[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0] * tm).sum(1).cpu())
        return torch.cat(out)


def loss(P, T, U, trip):
    """natural.nat_loss with all layers patched. U [layers, d, r]; trip: [(A ids, B ids, words of Y)]"""
    Q = torch.linalg.qr(U)[0]; J, I, K, S = [], [], [], []
    for A, B, Y in trip:
        t, at = [], []
        for w in Y: at.append(len(t)); t = t + P.ids(" " + w)
        for a, b in ((A, B), (B, A)): I += [len(J)] * len(at); K += list(range(len(at))); S += [len(a) - 1 + k for k in at]; J.append((P.ctx(a), P.ctx(b)[2], t))
    lp = lambda u: torch.log_softmax(P.logits(J, u)[0][I, S], -1)
    with torch.no_grad(): c = lp(None); tc = T.tags(c, T.Mt); pos = {q: n for n, q in enumerate(zip(I, K))}; goal = tc[[pos[i ^ 1, k] for i, k in zip(I, K)]]
    p = lp({l: Q[l] for l in range(len(Q))}); f = kl(goal, T.tags(p, T.Mt)).sum() / kl(goal, tc).sum(); return f + W_LE * T.words_js(p, c), float(f.detach())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["saved", "train"]); ap.add_argument("--train", default="natural", choices=["natural", "narrow"]); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--layers", default="", choices=["", "all 12", "3-7", "6"], help="saved mode: only this layer set"); ap.add_argument("--more", default="", choices=["", "AP", "DP", "GEN"], help="saved mode: test only real sentences of this alternation, with five more treebanks"); ap.add_argument("--joint", action="store_true", help="saved mode: the rank-32 subspaces of train mode instead"); ap.add_argument("--keep", default="", help="saved mode: test only these subspaces, separated by commas"); ap.add_argument("--only", default="", help="narrow: only this training set, e.g. AP+DP"); ap.add_argument("--iters", type=int, default=2400); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; sm = a.smoke; model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d, nl = model.cfg.d_model, model.cfg.n_layers
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); ids = D.ids; D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held)); P = Patch(model, ids, dev); X = stimuli(D); K = split(X)
    out = HERE / "results_alllayers" / (("smoke_" if sm else "") + ("saved" if a.mode == "saved" else f"train_{a.train}_r{a.rank}") + (f"_{a.layers or a.only}".replace(" ", "") if a.layers or a.only else "") + ("_joint" if a.joint else "") + (f"_more{a.more}" if a.more else "") + f"_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)

    # --- subspaces. sets: {(layer set, name): {layer: U or None}}
    C = corpus(); fo = fold_of(C); docs = sorted({c[0] for c in C}); random.Random(0).shuffle(docs); val_docs = set(docs[len(docs) // 10:len(docs) // 5]); F = {"train": [], "val": []}
    for x, y in zip(C, C[1:]):
        if x[0] == y[0] and x[2] and y[2] and len(ids(x[1])) > SEG and fo[x[0]] == 1: F["val" if x[0] in val_docs else "train"].append((ids(x[1]), y[1].split()[:12], x[0]))
    pool = {k: {f: [(ids(text(x[g])), text(x[g]).split(), {stem(w) for w in content(*x[X[f][0]], *x[X[f][1]])}) for x in K[f][k] for g in X[f][:2]] for f in X} for k in ("train", "val")}
    def draw(sets, k, m, rng):
        res = []
        while len(res) < m:
            if sets == ("natural",): x, z = rng.choice(F[k]), rng.choice(F[k]); ok = x[2] != z[2]; y = x[1]
            else: x, z, q = (rng.choice(pool[k][rng.choice(sets)]) for _ in range(3)); ok = x[0] != z[0] and not q[2] & (x[2] | z[2]); y = q[1]
            if ok: res.append((x[0], z[0], y))
        return res
    def pca(which, r):
        src = [x[0] for x in F["train"]] if which == "natural" else [q[0] for f in X for q in pool["train"][f]]; mu = torch.stack([P.ctx(q)[3] for q in (src[:200] if sm else src)], 1); return torch.linalg.svd(mu - mu.mean(1, keepdim=True), full_matrices=False)[2][:, :r].transpose(1, 2)
    g = torch.Generator().manual_seed(21); rnd = lambda r: torch.linalg.qr(torch.randn(nl, d, r, generator=g))[0].to(dev); info, sets = {}, {}
    if a.mode == "saved":
        S = {}
        for w in ("natural", "narrow"):
            Z = [torch.load(HERE / f"results_sweep/layer{l}_{w}_seed{a.seed}/trained.pt")["U"] for l in range(nl)]
            for k in Z[0]: S[k] = torch.stack([z[k] for z in Z]).to(dev)
        if a.joint: S = {k: u.to(dev) for f in sorted((HERE / "results_alllayers").glob(f"train_*_r32*_seed{a.seed}/trained.pt")) for k, u in torch.load(f)["U"].items()}; assert len(S) == 5, list(S)
        S |= {"PCA (natural)": pca("natural", RANK), "PCA (narrow)": pca("narrow", 32), "random": rnd(RANK), "whole activation": None}
        if a.keep: S = {k: S[k] for k in a.keep.split(",")}
        for nm, ls in (("all 12", range(nl)), ("3-7", range(3, 8)), ("6", [6])):
            if a.layers in ("", nm): sets |= {(nm, k): {l: None if u is None else u[l] for l in ls} for k, u in S.items()}
    else:
        T = Nat(model, D, 6, dev, matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items])), a.seed)                     # only for its tag functions
        with torch.no_grad(): v = draw(("natural",), "val", 4, random.Random(0)); z = loss(P, T, torch.linalg.qr(torch.randn(nl, d, d, device=dev))[0], v)[1]; assert z < .9, z             # swapping everything imitates the other context
        def fit(s):
            rng = random.Random(a.seed); torch.manual_seed(a.seed); U = torch.randn(nl, d, a.rank, device=dev).requires_grad_(); opt = torch.optim.Adam([U], lr=1e-2); V = [draw(s, "val", 16, random.Random(q)) for q in range(1 if sm else 6)]; best, stale = 1e9, 0; step = 10 if sm else 40
            for it in range(20 if sm else a.iters):
                if it % step == 0:
                    with torch.no_grad(): r = [loss(P, T, U, v) for v in V]; v = sum(float(q[0]) for q in r) / len(r); ft = sum(q[1] for q in r) / len(r)
                    if v < best - 1e-3: best, stale, keep, inf = v, 0, torch.linalg.qr(U)[0].detach().clone(), dict(best_iter=it, val=v, fit=ft)
                    else:
                        stale += 1
                        if stale >= 6: break
                opt.zero_grad(); loss(P, T, U, draw(s, "train", 16, rng))[0].backward(); opt.step()
            return keep, dict(inf, last=it)
        S = {}
        for s in ([("natural",)] if a.train == "natural" else [s for s in NARROW if a.only in ("", "+".join(s))]):
            k = "+".join(s); S[k], info[k] = fit(s); print(f"trained on {k}, all layers, rank {a.rank}: " + str({q: round(w, 3) for q, w in info[k].items()}) + f" {time.time() - t0:.0f}s", flush=True); torch.save(dict(U={q: w.cpu() for q, w in S.items()}, info=info), out / "trained.pt")
        S |= {f"PCA ({a.train})": pca(a.train, a.rank), "random": rnd(a.rank)}; sets = {("all 12", k): {l: u[l] for l in range(nl)} for k, u in S.items()}
    zero = {l: torch.zeros(d, 1, device=dev) for l in range(nl)}

    # --- tests
    rows, units, rb = [], {}, random.Random(1); KINDS = ("swap", "same", "remove")
    def table(data, meas, group, unit):
        """meas(kind, U) -> [form 0, form 1] per job group; group: average to independent units. alt = data without ' full' / 'real '"""
        c = meas(None, None); b = group(c[1] - c[0]); n = len(b); alt = data.replace(" full", "").replace("real ", "").replace("own", ""); bs = [[rb.randrange(n) for _ in range(n)] for _ in range(500)]; e = sorted(100 * float(b[s].mean()) for s in bs); print(f"\n[{data}] effect {100 * float(b.mean()):+.1f} points [{e[12]:+.1f}, {e[487]:+.1f}], {n} {unit}", flush=True); units[data, "effect"] = b
        assert torch.allclose(meas("swap", zero), c, atol=3e-3); rows.append(dict(data=data, layers="", subspace="", test="effect", percent=100 * float(b.mean()), lo=e[12], hi=e[487], n=n, seen=""))
        for (ls, k), U in sets.items():
            line = ""
            for kind in KINDS:
                if kind == "remove" and k == "whole activation": continue
                q = meas(kind, U); v = group(((q[0] - c[0]) + (c[1] - q[1])) / 2) if kind == "swap" else b - group(q[1] - q[0]); f = lambda s: 100 * float(v[s].mean() / b[s].mean()); r = sorted(f(s) for s in bs); units[data, ls, k, kind] = v
                rows.append(dict(data=data, layers=ls, subspace=k, test=kind, percent=f(list(range(n))), lo=r[12], hi=r[487], n=n, seen=int(alt in k.split("+")))); line += f"   {kind} {rows[-1]['percent']:4.0f} [{r[12]:.0f}, {r[487]:.0f}]".ljust(28)
            print(f"   {ls:7}{k:18}{line}", flush=True)
        save(out / "results.csv", rows)

    own = [dict(ACT=[*x["ACT"].rstrip(".").split()], PAS=(lambda w: [w[0], w[1], " ".join(w[2:5]), w[5], w[6]])(x["PAS"].rstrip(".").split()), verb=x["pp"]) for x in D.split["test"]]
    for f, (f0, f1, Q) in ({f: (*X[f][:2], K[f]["test"]) for f in X} | {f"{f} full": (*X[f][:2], X[f][2]) for f in X} | {"APown": ("ACT", "PAS", own)}).items():
        if a.more: break
        rng = random.Random(0); J = []                                                                                       # same draws as in sweep.py
        for i, y in enumerate(Q[:6] if sm else Q):
            cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [x for x in Q if not cy & {stem(w) for w in content(*x[f0], *x[f1])}]
            for x in rng.sample(ok, min(4, len(ok))): J.append((i, x, rng.choice([z for z in Q if z is not x]), y))
        c_ = lambda x, k: P.ctx(text(x[k])); used = list({id(j[1]): j[1] for j in J}.values()); pm = torch.stack([c_(x, k)[2] for x in used for k in (f0, f1)]).mean(0); item = torch.tensor([j[0] for j in J])
        def meas(kind, U):
            A = P.score([(c_(x, k), None if kind is None else pm if kind == "remove" else c_(z, o if kind == "swap" else k)[2], ids(" " + text(y[t]))) for k, o in ((f0, f1), (f1, f0)) for t in (f0, f1) for _, x, z, y in J], U).view(2, 2, -1); return torch.sigmoid(A[:, 1] - A[:, 0])
        table(f, meas, lambda v: torch.stack([v[item == i].mean() for i in item.unique()]), "items")

    M, _, _ = matched(cap=1000, extra=True) if a.more else matched()
    for alt, (f0, f1) in PAIRS.items():                                                                                      # real sentences as primes, same pairs and targets as realall.py
        if a.more not in ("", alt): continue
        Q = M[alt][:10 if sm else None]; Y = X[alt][3]; t0n, t1n = X[alt][:2]; rng = random.Random(0); G = []
        for x in Q: cx = {stem(w) for w in content(*x)}; ok = [y for y in Y if not cx & {stem(w) for w in content(*y[t0n], *y[t1n])}]; G.append(rng.sample(ok, min(8, len(ok))))
        own_ = torch.tensor([i for i, t in enumerate(G) for _ in t]); pm = torch.stack([P.ctx(x[k])[2] for x in Q for k in (0, 1)]).mean(0); nq = len(Q)
        def meas(kind, U):
            A = P.score([(P.ctx(Q[i][k]), None if kind is None else pm if kind == "remove" else P.ctx(Q[i][1 - k] if kind == "swap" else Q[(i + 1) % nq][k])[2], ids(" " + text(y[t]))) for k in (0, 1) for t in (t0n, t1n) for i, ys in enumerate(G) for y in ys], U).view(2, 2, -1); return torch.sigmoid(A[:, 1] - A[:, 0])
        table(f"real {alt}", meas, lambda v: torch.stack([v[own_ == i].mean() for i in range(nq)]), f"pairs ({f1} vs {f0})")

    if a.more: torch.save(units | {"pairs": M[a.more]}, out / "units.pt"); json.dump(vars(a), open(out / "info.json", "w"), indent=1); return print(f"saved {out}  {time.time() - t0:.0f}s")
    R = list(csv.DictReader(open(HERE / "results_realpas/layer6_rank32_natural_seed42_seg_fold0/sets.csv")))[:10 if sm else None]; pp, ob = D.C["pp"] + D.C["pp_new"], D.C["obj"]; subj = D.new_subj[:3]; W = {(i, k): P.ctx(r[k]) for i, r in enumerate(R) for k in ("PAS", "be")}; ban = [{t for k in ("PAS", "be", "any") for t in ids(" " + r[k])} - set(ob) for r in R]; pm = torch.stack([c[2] for c in W.values()]).mean(0); nr = len(R)
    good = [[t for t in pp if t not in b] for b in ban]
    def meas(kind, U):
        q = P.score([(W[i, k], None if kind is None else pm if kind == "remove" else W[(i, o) if kind == "swap" else ((i + 1) % nr, k)][2], ids(f" {j} {w}")) for k, o in (("be", "PAS"), ("PAS", "be")) for i in range(nr) for j in subj for w in ("is", "was")], U, last=True); m = len(subj) * 2
        return torch.tensor([float(torch.sigmoid(lse(q[n], good[(n // m) % nr]) - lse(q[n], ob))) for n in range(len(q))]).view(2, nr, m).mean(2)
    table("real passives, participle", meas, lambda v: v, "matched sets")
    torch.save(units, out / "units.pt"); json.dump(dict(vars(a), train_info=info), open(out / "info.json", "w"), indent=1); print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
