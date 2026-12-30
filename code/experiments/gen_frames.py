"""Genitive priming with other sentence frames (Section 4.3) -> $H3_OUT/gen_frames.pt
"""
import random, torch
import end_parts
from alllayers import Patch
from prep_struct import tools
from sentence_priming import content, stem, stimuli, text
from sets2 import OUT, as_dict, subspaces
from steer import CODE
assert end_parts.MODE == 2; torch.set_grad_enabled(False); dev = "cuda"; model, D, _ = tools(dev); P = Patch(model, D.ids, dev); X = stimuli(D)["GEN"]; f0, f1, Q = X[:3]; n = lambda s: len(D.ids(s)); S = subspaces(dev); S = {k: S[k] for k in ("rank 64", "random 64", "random 64, draw 22", "random 64, draw 23", "whole activation")}
FR = {"same frame (classic)": lambda g, q: f"The {g} {q}.", "subject, other verb": lambda g, q: f"The {g} fell down.", "object": lambda g, q: f"They saw the {g}.", "object, longer sentence": lambda g, q: f"After lunch we talked about the {g} for a while."}; out = {}
for name, fr in FR.items():
    E, J, rng = [], [], random.Random(0)
    for i, x in enumerate(Q):
        _, a, _, h, q = x["POS"]; l = fr(f"{h} of the {a}", q)
        s = next((s for s in (fr(f"{a}'s {w} {h}", q) for w in ("nice", "very nice")) if n(s) == n(l)), None)
        if s: E.append(dict(i=i, t=(s, l), n=n(l), c={stem(w) for w in content(*x[f0], *x[f1])}))
    for i, y in enumerate(Q):
        cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [e for e in E if not e["c"] & cy]
        for x in rng.sample(ok, min(6, len(ok))):
            z = [e for e in E if e["i"] != x["i"] and e["n"] == x["n"]]
            if z: J.append((i, x, rng.choice(z), y))
    it = torch.tensor([j[0] for j in J]); g = lambda v: torch.stack([v[it == i].mean() for i in it.unique()])
    def lo(kind, U): A = P.score([(P.ctx(x["t"][k]), None if kind is None else P.ctx(z["t"][1 - k])[2], D.ids(" " + text(y[t]))) for k in (0, 1) for t in (f0, f1) for _, x, z, y in J], U).view(2, 2, -1); return A[:, 1] - A[:, 0]
    c = lo(None, None); b = g(c[1] - c[0]); bp = g(torch.sigmoid(c[1]) - torch.sigmoid(c[0])); B = torch.randint(len(b), (4000, len(b)), generator=torch.Generator().manual_seed(0)); ci = lambda v, m=1: [round(m * float(v.mean()), 2), *(round(m * float(q), 2) for q in torch.quantile(v[B].mean(1), torch.tensor([.025, .975])))]
    out[name] = dict(full=(ci(b), ci(bp, 100))); print(f"\n[{name}] {E[0]['t']}  {len(J)} pairs\n  full priming: log odds {ci(b)}  points {ci(bp, 100)}", flush=True)
    for k, u in S.items():
        q = lo("swap", as_dict(u)); m = g(((q[0] - c[0]) + (c[1] - q[1])) / 2); s = torch.sigmoid; mp = g(((s(q[0]) - s(c[0])) + (s(c[1]) - s(q[1]))) / 2); out[name][k] = (ci(m), ci(mp, 100)); print(f"  {k:20} log odds {ci(m)} = {100 * m.mean() / b.mean():.0f}%   points {ci(mp, 100)} = {100 * mp.mean() / bp.mean():.0f}%", flush=True)
torch.save(out, CODE / OUT / "gen_frames.pt")
