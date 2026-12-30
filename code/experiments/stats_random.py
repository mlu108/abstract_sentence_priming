"""Trained subspaces against 20 random subspaces of rank 64: paired differences (trained - mean of the random draws, same items / swaps) -> results/st/stats.csv
95% interval and two-sided p: bootstrap over items (swaps for leakage) AND over random draws, 10000 times; Holm over the 4 setups x 8 measures. 'above' = how many of the 20 draws lie below the trained mean."""
import csv, glob, torch
from collections import defaultdict
P = defaultdict(dict); g = torch.Generator().manual_seed(0); BN = 10000; R = [f"random {i}" for i in range(21, 41)]; T = ["sep all", "sep content", "joint all", "joint content", "whole activation"]
for f in sorted(glob.glob("results/st/abs_prime_*.pt")):
    for k, v in torch.load(f, weights_only=False).items():
        if k[2] != "full": P[k[:2]][k[2]] = 100 * v["items"].double()
Z = [torch.load(f"results/st/items_{i}.pt") for i in range(5)]; assert all((z["swap"] == Z[0]["swap"]).all() and torch.allclose(z["copy"]["real B"], Z[0]["copy"]["real B"], atol=1e-3) for z in Z); sw = Z[0]["swap"]; has = Z[0]["has"]; N = int(sw.max()) + 1
agg = lambda v, m: torch.zeros(N, dtype=torch.double).index_add_(0, sw[m], v[m].double()); al = torch.ones_like(has); rows = []
def boot(num, den):
    """num {name: [items]}, den [items]: ratio of sums; (point, draws of the bootstrap) for each trained minus random"""
    n = len(den); M = torch.stack([num[k] for k in T + R], 1); w = torch.stack([torch.bincount(torch.randint(n, (n,), generator=g), minlength=n) for _ in range(BN)]).double(); V = (w @ M) / (w @ den)[:, None]; d = torch.randint(20, (BN, 20), generator=g); r = V[:, 5:].gather(1, d).mean(1); m = M.sum(0) / den.sum()
    return m, V[:, :5] - r[:, None]
S = {f"{s} {f}": (P[f, s], torch.ones(len(next(iter(P[f, s].values()))), dtype=torch.double)) for s in ("classic", "real") for f in ("AP", "DP", "GEN")}
S["shift"] = ({k: 100 * agg(v, al) for z in Z for k, v in z["shift"].items()}, agg(torch.ones(len(sw)), al)); S["copy"] = ({k: 100 * agg(v, has) for z in Z for k, v in z["copy"].items()}, agg(Z[0]["copy"]["real B"], has))
for name, (num, den) in S.items():
    assert set(T + R) <= set(num), (name, set(T + R) - set(num)); m, D = boot(num, den)
    for j, t in enumerate(T): q = torch.quantile(D[:, j], torch.tensor([.025, .975], dtype=torch.double)); p = min(1, 2 * (min(int((D[:, j] <= 0).sum()), int((D[:, j] >= 0).sum())) + 1) / (BN + 1)); rows.append([name, t, float(m[j]), float(m[5:].mean()), float(m[5:].min()), float(m[5:].max()), float(m[j] - m[5:].mean()), float(q[0]), float(q[1]), p, int((m[5:] < m[j]).sum()), len(den)])
o = sorted((r for r in rows if r[1] != "whole activation"), key=lambda r: r[9]); c = 0
for i, r in enumerate(o): c = max(c, min(1, r[9] * (len(o) - i))); r.append(c)
[r.append(r[9]) for r in rows if len(r) == 12]
csv.writer(open("results/st/stats.csv", "w")).writerows([("measure", "setup", "mean", "random mean", "random min", "random max", "difference", "low", "high", "p", "draws below", "n", "p Holm"), *rows])
MM = []
for name, (num, den) in S.items():                                         # mean and 95% interval of every subspace itself (figures)
    n = len(den); w = torch.stack([torch.bincount(torch.randint(n, (n,), generator=g), minlength=n) for _ in range(4000)]).double()
    for t in T: q = torch.quantile((w @ num[t]) / (w @ den), torch.tensor([.025, .975], dtype=torch.double)); MM.append((name, t, float(num[t].sum() / den.sum()), float(q[0]), float(q[1])))
csv.writer(open("results/st/means.csv", "w")).writerows([("measure", "setup", "mean", "low", "high"), *MM])
for r in rows: print(f"{r[0]:13} {r[1]:17} {r[2]:6.2f} random {r[3]:5.2f} ({r[4]:.2f}-{r[5]:.2f})  diff {r[6]:+6.2f} [{r[7]:+.2f}, {r[8]:+.2f}]  p {r[9]:.4f}  Holm {r[12]:.4f}  above {r[10]}/20  n {r[11]}")
