"""Steering curves of the appendix: x = steering strength, y = effect.   python plot_curve.py perlayer|joint
-> report/figs_{model}/curve_{gen,pos}.pdf, results/rep/{model}_final/curve/curve.csv, and the numbers of the table in Section 4.5
95% intervals: bootstrap over the 48 contexts (paired with no steering). p: share of bootstrap means on the other side of 0, two-sided, Holm over the 12 structures at strength 4."""
import csv, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
MD = sys.argv[1]; C = Path(__file__).resolve().parents[2]; E = C / "results/rep"; F = C / f"report/figs_{MD}"; ld = lambda f: torch.load(f, weights_only=False)
D = [E / f"{MD}_final/curve", *[E / "perlayer_final/curve"] * 3]; Z = [np.load(d / f"has_{i}.npz") for i, d in enumerate(D)]; T = [ld(d / f"{i}.pt") for i, d in enumerate(D)]; N = T[0]["names"]; X = sorted({int(k.split("|")[0]) for k in Z[0].files}); OUR, RND = {"perlayer": "#257de0", "joint": "#d9591f"}[MD], "#8f8d86"
rng = np.random.default_rng(0); B = rng.integers(48, size=(10000, 48)); m = len(N)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
gen = lambda z, x, j: 100 * (z["0|none"] if x == 0 else z[f"{x}|{N[j]}"])[..., j].mean(1)                                          # [48 contexts], % of texts that have structure j
def pos(t, x, j):
    """own direction minus the mean of the 11 other directions, on the test sentences of structure j (log P per word) [48]"""
    if x == 0: return np.zeros(48)
    q = np.stack([t["R"][x, s].view(48, m, -1).mean(2)[:, j].numpy() for s in N]); return q[j] - np.delete(q, j, 0).mean(0)
ci = lambda v: np.percentile(v[B].mean(1), [2.5, 97.5]); rows = []
for name, f, yl in (("gen", gen, "% of written sentences"), ("pos", pos, "log P per word, own minus other directions")):
    fig, ax = plt.subplots(3, 4, figsize=(10, 6.3), constrained_layout=True, sharex=True); src = Z if name == "gen" else T
    for j, a in enumerate(ax.flat):
        V = [[f(s, x, j) for x in X] for s in src]; me = [v.mean() for v in V[0]]; c = np.array([ci(v) for v in V[0]]); r = np.array([[v.mean() for v in w] for w in V[1:]])
        a.fill_between(X, c[:, 0], c[:, 1], color=OUR, alpha=.18, lw=0); a.fill_between(X, r.min(0), r.max(0), color=RND, alpha=.25, lw=0); a.plot(X, r.mean(0), color=RND, lw=1.8, marker="s", ms=3.5, label="random subspaces (mean and range of 3)"); a.plot(X, me, color=OUR, lw=2, marker="o", ms=4, label="trained subspace (95% interval)")
        a.axhline(me[0], color="#777777", lw=.9, ls="--", label="no steering"); a.set_title(N[j]); a.set_xticks(X); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0); name == "gen" and a.set_ylim(0)
        for x, v, w in zip(X, V[0], r.T):
            d = v - V[0][0]; b = d[B].mean(1); p = min(1, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (len(B) + 1)); rows.append(dict(measure=name, structure=N[j], strength=x, trained=v.mean(), rise=d.mean(), low=np.percentile(b, 2.5), high=np.percentile(b, 97.5), p=p, random_mean=w.mean(), random_min=w.min(), random_max=w.max()))
    [a.set_xlabel("steering strength") for a in ax[-1]]; fig.supylabel(yl, fontsize=9, color="#555555"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=8.5); fig.savefig(F / f"curve_{name}.pdf", bbox_inches="tight"); fig.savefig(F / f"curve_{name}.png", dpi=80, bbox_inches="tight")
for n in ("gen", "pos"):
    q = sorted((r for r in rows if r["measure"] == n and r["strength"] == 4), key=lambda r: r["p"]); h = 0
    for i, r in enumerate(q): h = max(h, min(1, r["p"] * (len(q) - i))); r["holm"] = h
w = csv.DictWriter(open(D[0] / "curve.csv", "w"), [*rows[0], "holm"]); w.writeheader(); w.writerows(rows)
for n in ("gen", "pos"):
    print("###", n)
    for j, s in enumerate(N): R = [r for r in rows if r["measure"] == n and r["structure"] == s]; q = R[X.index(4)]; print(f"  {s:10}" + " ".join(f"{r['trained']:7.2f}" for r in R) + f" | x4 rise {q['rise']:+.2f} [{q['low']:+.2f}, {q['high']:+.2f}] Holm {q['holm']:.4f} | random " + " ".join(f"{r['random_mean']:6.2f}" for r in R) + f" (x4 {q['random_min']:.2f}-{q['random_max']:.2f})")
print("### log P per token without steering", {x: (round(float(torch.cat([T[0]["F"][x, s] for s in (N if x else ["none"])]).mean()), 2), round(float(np.mean([torch.cat([t["F"][x, s] for s in (N if x else ["none"])]).mean() for t in T[1:]])), 2)) for x in X})
