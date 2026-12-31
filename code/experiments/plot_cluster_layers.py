"""Figure and table of the layer-by-layer cluster test (cluster_layers.py)   python plot_cluster_layers.py   -> figs_joint/cluster_layers.pdf, cluster_tsne.pdf, results/cluster_layers/summary.csv"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.manifold import TSNE
H = Path(__file__).resolve().parents[2]; O = H / "results/cluster_layers"; F = H / "report/figs_joint"; L = np.arange(12)
D = pd.concat([pd.read_csv(O / f"{p}_{s}.csv").assign(part=p, draw=s) for p in ("synth", "abstract", "natural") for s in range(3)]); D = D[D.space != "words"]
A = D.groupby(["part", "grouping", "position", "space", "layer"])[["auc", "knn", "ari"]].mean()                          # mean over the three draws of sentences
def curve(part, g, pos, m, sp): x = A.loc[part, g, pos][m].unstack("layer"); return x[x.index.str.startswith(sp)].dropna(how="all")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9, "axes.titlelocation": "left", "legend.frameon": False})
C = {"structure": "#d9591f", "nouns": "#257de0"}
fig, ax = plt.subplots(2, 3, figsize=(10, 5.4), constrained_layout=True)
def draw(a, part, g, pos, m, c, lab):
    r = curve(part, g, pos, m, "random"); j = curve(part, g, pos, m, "joint"); a.fill_between(L, r.min(), r.max(), color=c, alpha=.16, lw=0, label=f"{lab}: random subspaces (range)"); a.plot(L, j.mean(), color=c, lw=2, marker="o", ms=4, label=f"{lab}: trained subspace"); w = curve(part, g, pos, m, "whole"); a.plot(L, w.iloc[0], color=c, lw=1.2, ls=":", label=f"{lab}: whole representation")
def fin(a, t, y, lim, base): a.set_title(t); a.set_ylabel(y); a.set_ylim(*lim); a.axhline(base, color="#8f8d86", lw=.8); a.set_xticks(L); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0)
nat = "content word"
for k, (pos, t) in enumerate((("ctx_mean", "sentence itself"), ("next1", "next sentence"))):
    for g in ("structure", "nouns"): draw(ax[k, 1], "synth", g, pos, "auc", C[g], g)
    fin(ax[k, 1], f"{'BE'[k]}  Invented, {t}", "same group closer (%)", (45, 101), 50)
    for g, c in (("structure", C["structure"]), (nat, C["nouns"])): draw(ax[k, 0], "natural", g, pos, "auc", c, g)
    fin(ax[k, 0], f"{'AD'[k]}  Natural, {t}", "same group closer (%)", (45, 101), 50)
    draw(ax[k, 2], "abstract", "structure, no shared word", pos, "auc", C["structure"], "structure"); fin(ax[k, 2], f"{'CF'[k]}  Invented, no shared word, {t}", "same group closer (%)", (45, 101), 50)
[a.set_xlabel("layer") for a in ax[1]]; h, l = ax[0, 1].get_legend_handles_labels(); fig.legend(h, [x.replace("nouns", "nouns / content word") for x in l], loc="outside upper center", ncol=3, fontsize=8)
[fig.savefig(F / f"cluster_layers.{e}", dpi=90, bbox_inches="tight") for e in ("pdf", "png")]
z = torch.load(O / "synth_0.pt", weights_only=False); G = z["groups"]; PAL = ["#d9591f", "#257de0", "#2a9d6f", "#8a5cc2", "#c9a227", "#c2407a", "#3a3a38", "#4fb3bf"]; LS = (1, 4, 6, 8, 11); fig, ax = plt.subplots(2, 5, figsize=(10, 4.4), constrained_layout=True)
for j, l in enumerate(LS):
    x = z["coords"]["ctx_mean", l].numpy(); e = TSNE(random_state=0, metric="cosine", init="random", perplexity=30).fit_transform(x)
    for i, g in enumerate(("structure", "nouns")):
        y = G[g][1]; a = ax[i, j]; u = list(dict.fromkeys(y.tolist()))
        for q, v in enumerate(u): a.scatter(*e[y == v].T, s=5, color=PAL[q], lw=0, label=str(v) if g == "structure" else ("monk pilot farmer doctor artist soldier teacher chef".split()[v]))
        a.set(xticks=[], yticks=[]); a.set_title(f"layer {l}" if i == 0 else "", loc="center")
        if j == 0: a.set_ylabel(f"colour = {'structure' if i == 0 else 'shared nouns'}")
        if j == 4: a.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=7.5, markerscale=2, handletextpad=.1)
[fig.savefig(F / f"cluster_tsne.{e}", dpi=90, bbox_inches="tight") for e in ("pdf", "png")]
rows = []
for (p, g, pos), _ in A.groupby(level=[0, 1, 2]):
    for m in ("auc", "ari", "knn"):
        r, j = curve(p, g, pos, m, "random"), curve(p, g, pos, m, "joint")
        if len(r) and len(j):
            for l in L:
                if l in j and l in r and not j[l].isna().all(): rows.append((p, g, pos, m, l, j[l].mean(), j[l].min(), j[l].max(), r[l].mean(), r[l].min(), r[l].max(), float(curve(p, g, pos, m, "whole")[l].iloc[0])))
pd.DataFrame(rows, columns="part grouping position measure layer trained trained_min trained_max random random_min random_max whole".split()).to_csv(O / "summary.csv", index=False); print("done")
