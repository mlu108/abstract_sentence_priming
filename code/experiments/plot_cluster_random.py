"""Figure: the trained subspace against 20 random subspaces, clustering in every layer (cluster_layers.py)   python plot_cluster_random.py   -> figs_joint/cluster_random.pdf"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parents[2]; O = H / "results/cluster_layers"; F = H / "report/figs_joint"; L = np.arange(12)
D = pd.concat([pd.read_csv(O / f"{p}_{s}.csv").assign(part=p) for p in ("synth", "abstract", "natural") for s in range(3)]); A = D[D.position == "ctx_mean"].groupby(["part", "grouping", "space", "layer"]).auc.mean()
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
P = [("natural", "structure, no shared word", "A  Natural: same structure, no shared word", 1), ("natural", "content word", "B  Natural: same content word", -1), ("abstract", "structure, no shared word", "C  Invented: same structure, no shared word", 1), ("synth", "nouns", "D  Invented: same nouns", -1)]
fig, ax = plt.subplots(2, 2, figsize=(9.4, 6), constrained_layout=True, sharex=True)
for a, (p, g, t, sign) in zip(ax.flat, P):
    x = A.loc[p, g].unstack("layer")[L]; r, j, w = x[x.index.str.startswith("random")], x[x.index.str.startswith("joint")], x.loc["whole"]; assert len(r) == 20 and len(j) == 3
    C = "#d9591f" if sign > 0 else "#257de0"; a.plot(L, w, color="#191919", lw=1.2, ls=":", label="whole representation"); a.plot(np.tile(L, 20), r.values.ravel(), "o", ms=3.5, color="#8f8d86", alpha=.55, mew=0, label="20 random subspaces"); a.plot(L, j.mean(), color=C, lw=1.5, alpha=.7)
    up, dn = (j.min() > r.max()).values, (j.max() < r.min()).values; out = up | dn
    for k in range(3): a.plot(L[out], j.values[k][out], "o", ms=5.5, color=C, mew=0); a.plot(L[~out], j.values[k][~out], "o", ms=5.5, mfc="white", mec=C, mew=1.2)
    a.set_title(t); a.set_xticks(L); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0); a.margins(y=.08)
    print(t, "| above all 20:", list(L[up]), "| below all 20:", list(L[dn])); [print(f"   {n:8}", " ".join(f"{v:5.1f}" for v in q)) for n, q in (("trained", j.mean()), ("random", r.mean()), ("rmin", r.min()), ("rmax", r.max()), ("whole", w))]
[a.set_xlabel("layer") for a in ax[1]]; [a.set_ylabel("same group closer (%)") for a in ax[:, 0]]
from matplotlib.lines import Line2D
h, l = ax[0, 0].get_legend_handles_labels(); h += [Line2D([], [], marker="o", ls="", ms=5.5, color="#555555"), Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec="#555555")]; l += ["trained (3 seeds), outside the random range", "trained, inside the random range"]
fig.legend(h, l, loc="outside upper center", ncol=4, fontsize=8.5); [fig.savefig(F / f"cluster_random.{e}", dpi=100, bbox_inches="tight") for e in ("pdf", "png")]
