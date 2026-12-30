"""Priming moved by the swap, in percentage points, per item (Section 4.1). Family H3_FAM = AP | DP | GEN; classic and natural primes -> $H3_OUT/abs_prime_{family}_{part}.pt

1 per word of the next sentence: log P(word | prime with the same structure) - log P(word | prime with the other structure), given the words before it.
  moved = the same difference that the swap produces: (a) prime of the other structure + subspace of a same-structure donor rises, (b) the reverse falls; mean of the two.
2 per token of the PRIME: only the token at distance k from the end (0 = the period) is swapped: % of the whole-sentence priming (P_N) that moves.
"""
import random, torch
import end_parts
from alllayers import Patch
from equal_prime import forms
from prep_struct import tools
from realsix import PAIRS, matched
from sentence_priming import content, stem, stimuli, text
from sets2 import OUT, as_dict, subspaces
from steer import CODE
assert end_parts.MODE == 2; torch.set_grad_enabled(False); dev = "cuda"; model, D, _ = tools(dev); P = Patch(model, D.ids, dev); X = stimuli(D); n = lambda s: len(D.ids(s)); S = subspaces(dev); S = dict(S); import os; SAVE = {}; out = {}
def words(jobs, U=None):
    """[(ctx, values, [ids of each word])] -> log P per word [job, word]"""
    res = []
    for b in range(0, len(jobs), 256):
        A = jobs[b:b + 256]; h, x = P.logits([(c, v, sum(t, [])) for c, v, t in A], U); lp = torch.log_softmax(h[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]; r = torch.zeros(len(A), max(len(t) for _, _, t in A), device=dev)
        for i, (c, _, t) in enumerate(A):
            s = len(c[0]) - 1
            for k, w in enumerate(t): r[i, k] = lp[i, s:s + len(w)].sum(); s += len(w)
        res.append(r)
    m = max(r.shape[1] for r in res); return torch.cat([torch.nn.functional.pad(r, (0, m - r.shape[1])) for r in res]).cpu()
def split(s): w = s.rstrip(".").replace("'s", " 's").split(); return [D.ids(x if x == "'s" else " " + x) for x in w] + [D.ids(".")]
M = matched(cap=1000, extra=True)[0]
for f, src in [(f, s) for f in X if f == os.environ['H3_FAM'] for s in ("classic", "real")]:
    f0, f1, Q = X[f][:3]; E = []; rng = random.Random(0); J = []
    for i, x in enumerate(Q):
        for more in (0, 1): s, l = forms(f, x, more); s = next((s for s in s if n(s) == n(l)), None); E += [dict(i=i, more=more, t=(s, l), n=n(l), c={stem(w) for w in content(*x[f0], *x[f1])})] if s else []
    for i, y in enumerate(Q):
        cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [e for e in E if not e["c"] & cy]
        for x in rng.sample(ok, min(6, len(ok))):
            z = [e for e in E if e["i"] != x["i"] and e["n"] == x["n"] and e["more"] == x["more"]]
            if z: J.append((i, x, rng.choice(z), y))
    if src == "real":                                                                       # real sentences matched in length (within 3 words), nearest token; the next sentences are the same
        J, Z = [], M[f][:1000]
        for i, x in enumerate(Z): cx = {stem(w) for w in content(*x)}; ok = [y for y in Q if not cx & {stem(w) for w in content(*y[f0], *y[f1])}]; J += [(i, dict(t=x[:2]), dict(t=Z[(i + 1) % len(Z)][:2]), y) for y in rng.sample(ok, min(4, len(ok)))]
    it = torch.tensor([j[0] for j in J]); g = lambda v: torch.stack([v[it == i].mean(0) for i in it.unique()]); W = [[split(text(y[t])) for *_, y in J] for t in (f0, f1)]; assert all(sum(w, []) == D.ids(" " + text(y[t])) for k, t in enumerate((f0, f1)) for w, (*_, y) in zip(W[k], J)); out[f, src] = dict(words=[[w for w in text(Q[0][t]).rstrip(".").replace("'s", " 's").split()] + ["."] for t in (f0, f1)], res={}, prime={})
    def run(kind, U=None, only=None):
        """[prime form, target form] -> per word [items, words]"""
        R = {}
        for k in (0, 1):
            for t in (0, 1):
                jobs = []
                for (_, x, z, _), w in zip(J, W[t]):
                    c = P.ctx(x["t"][k]); v = None
                    if kind: v = P.ctx(z["t"][1 - k if kind == "swap" else k])[2]
                    if only is not None: v = v.clone(); own = c[2]; keep = [r for j, r in enumerate(c[1].tolist()) if j != len(c[0]) - 1 - only]; v[:, keep] = own[:, keep]
                    jobs.append((c, v, w))
                R[k, t] = words(jobs, U)
        return R
    c = run(None); out[f, src]["res"]["clean"] = [g(c[t, t] - c[1 - t, t]) for t in (0, 1)]; pn = lambda R: (lambda s: torch.sigmoid(s[1] - s[0]))([torch.stack([R[k, t].sum(1) for k in (0, 1)]) for t in (0, 1)]); c0 = pn(c); base = g(c0[1] - c0[0])
    print(f"\n[{f}, {src} primes] {len(J)} prime-target pairs, {len(base)} items; priming {100 * base.mean():+.1f} points")
    lo = lambda R: torch.stack([R[k, 1].sum(1) - R[k, 0].sum(1) for k in (0, 1)]); n_ = len(base); B = torch.randint(n_, (4000, n_), generator=torch.Generator().manual_seed(0)); ci = lambda v, m=1: f"{m * v.mean():+7.2f} [{', '.join(f'{m * float(q):+.2f}' for q in torch.quantile(v[B].mean(1), torch.tensor([.025, .975])))}]"
    l0 = lo(c); print(f"  P({f1}) after a {f0} prime {100 * g(c0[0]).mean():.1f}%, after a {f1} prime {100 * g(c0[1]).mean():.1f}%   priming in points {ci(base, 100)}   in log odds {ci(g(l0[1] - l0[0]))}   items primed in the right direction {100 * (base > 0).float().mean():.0f}%")
    bt = lambda v, m=100: [m * float(v.mean()), *(m * float(q) for q in torch.quantile(v[B].mean(1), torch.tensor([.025, .975])))]; SAVE[f, src, "full"] = dict(points=bt(base), logodds=bt(g(l0[1] - l0[0]), 1), p=[100 * float(g(c0[k]).mean()) for k in (0, 1)], items=len(base), pairs=len(J))
    for k, u in S.items():
        r = run("swap", as_dict(u)); p, l = pn(r), lo(r); mv = g(((p[0] - c0[0]) + (c0[1] - p[1])) / 2); ml = g(((l[0] - l0[0]) + (l0[1] - l[1])) / 2)
        print(f"  {k:32} P({f1}): {f0} prime {100 * g(p[0]).mean():.1f}%, {f1} prime {100 * g(p[1]).mean():.1f}%   moved: points {ci(mv, 100)}   log odds {ci(ml)}   {100 * mv.mean() / base.mean():.0f}% / {100 * ml.mean() / g(l0[1] - l0[0]).mean():.0f}%   items moved the right way {100 * (mv > 0).float().mean():.0f}%", flush=True)
        SAVE[f, src, k] = dict(points=bt(mv), logodds=bt(ml, 1), p=[100 * float(g(p[j]).mean()) for j in (0, 1)], right=100 * float((mv > 0).float().mean()), items=mv.clone()); torch.save(SAVE, CODE / OUT / f"abs_prime_{f}_{os.environ['H3_PART'][0]}.pt")
        for t in (0, 1): w = g((r[1 - t, t] - c[1 - t, t] + c[t, t] - r[t, t]) / 2).mean(0); full = g(c[t, t] - c[1 - t, t]).mean(0); print(f"      {(f0, f1)[t]:4} moved/full nats  " + "  ".join(f"{a} {x:+.2f}/{y:+.2f}" for a, x, y in zip(out[f, src]["words"][t], w, full)))
