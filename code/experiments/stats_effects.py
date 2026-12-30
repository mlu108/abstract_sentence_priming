"""Structural and lexical effect on held-out text: trained subspace against 20 random subspaces -> results/spec/effects_stats.csv   (Section 3.2)
Same test as stats_random.py: trained - mean of the random draws, bootstrap over swaps AND random draws (10000). Holm over effects x models.
share = (trained - random) / (whole representation - random): how far the subspace goes from random to the whole representation."""
import csv, torch
from pathlib import Path
E = Path(__file__).resolve().parents[2] / "results/spec"; Q = [torch.load(E / f"effects_{i}.pt", weights_only=False) for i in range(4)]; sw = Q[0]["swap"]; assert all((q["swap"] == sw).all() for q in Q); n = int(sw.max()) + 1; has = Q[0]["has"].double(); g = torch.Generator().manual_seed(0); BN = 10000
by = lambda v: torch.zeros(n, dtype=torch.double).index_add_(0, sw, v.double()); w = torch.stack([torch.bincount(torch.randint(n, (n,), generator=g), minlength=n) for _ in range(BN)]).double(); d = torch.randint(20, (BN, 20), generator=g); rows = []
R = [f"random {i}" for i in range(21, 41)]; T = ["joint content", "sep content"]; K = T + ["whole activation"] + R
for nm, num, den, s in (("structure", {k: v for q in Q for k, v in q["pos"].items()}, Q[0]["posden"], -1), ("lexical", {k: v for q in Q for k, v in q["lex"].items()}, Q[0]["lex"]["real B"], 1), ("copying", {k: v * has for q in Q for k, v in q["copy"].items()}, Q[0]["copy"]["real B"] * has, 1)):
    M = torch.stack([by(num[k]) for k in K], 1); y = by(den); f = lambda r: 100 * r if s > 0 else 100 - 100 * r; m = f(M.sum(0) / y.sum()); V = f((w @ M) / (w @ y)[:, None]); r = V[:, 3:].gather(1, d).mean(1)
    for j, t in enumerate(T):
        x = V[:, j] - r; sh = 100 * x / (V[:, 2] - r); q = lambda v: torch.quantile(v, torch.tensor([.025, .975], dtype=torch.double)).tolist(); rm = m[3:].mean()
        rows.append([nm, t, float(m[j]), float(rm), float(m[j] - rm), *q(x), min(1, 2 * (min(int((x <= 0).sum()), int((x >= 0).sum())) + 1) / (BN + 1)), int((m[3:] < m[j]).sum()), float(100 * (m[j] - rm) / (m[2] - rm)), *q(sh)])
c = 0
for i, r in enumerate(sorted(rows, key=lambda r: r[7])): c = max(c, min(1, r[7] * (len(rows) - i))); r.append(c)
csv.writer(open(E / "effects_stats.csv", "w")).writerows([("effect", "setup", "mean", "random mean", "difference", "low", "high", "p", "draws below", "share", "share low", "share high", "p Holm"), *rows])
for r in rows: print(f"{r[0]:10} {r[1]:14} {r[2]:5.1f} random {r[3]:5.1f} diff {r[4]:+5.1f} [{r[5]:+.1f}, {r[6]:+.1f}] p {r[7]:.4f} Holm {r[12]:.4f} above {r[8]}/20  share of the way to the whole representation {r[9]:.0f}% [{r[10]:.0f}, {r[11]:.0f}]")
