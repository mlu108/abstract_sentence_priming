"""Appendix figure: per-layer against joint training, with random and the whole representation -> report/figs_joint/perlayer.pdf"""
import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = Path(__file__).resolve().parents[2]; E = C / "results"; F = C / "report/figs_joint"; rd = lambda f: list(csv.DictReader(open(f)))
S = {(r["measure"], r["setup"]): r for r in rd(E / "st/stats.csv")}; I = {(r["measure"], r["setup"]): [float(r[k]) for k in ("mean", "low", "high")] for r in rd(E / "st/means.csv")}; O = {(r["effect"], r["subspace"]): [float(r[k]) for k in ("mean", "low", "high")] for r in rd(E / "spec/effects.csv")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
B = (("random", "Random subspaces (mean and range of 20)", "#b9b8b2"), ("sep content", "Per-layer training", "#257de0"), ("joint content", "Joint training (this report)", "#d9591f"), ("whole activation", "Whole representation", "#3a3a38"))
def val(g, k):
    if (g, k) in O: return O[g, k]
    return [float(S[g, "joint content"][q]) for q in ("random mean", "random min", "random max")] if k == "random" else I[g, k]
fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4), constrained_layout=True)
for a, G, L, t, yl, fmt in ((ax[0], ("real AP", "real DP", "real GEN"), ("ACT/PAS", "DO/PO", "'s/of"), "A  Natural priming moved", "percentage points", "{:.1f}"), (ax[1], ("classic AP", "classic DP", "classic GEN"), ("ACT/PAS", "DO/PO", "'s/of"), "B  Classic priming moved (own scale)", "percentage points", "{:.0f}"), (ax[2], ("structure", "lexical", "copying"), ("structure", "content-word\nterm", "copying"), "C  Structural and lexical effect", "% of really reading B", "{:.0f}")):
    for j, (k, lab, c) in enumerate(B):
        for i, g in enumerate(G): v = val(g, k); u = i + .21 * (j - 1.5); a.bar(u, v[0], .195, color=c, label=lab if i == 0 else None, zorder=2); a.plot([u, u], v[1:], color="#191919", lw=.8, zorder=3); a.annotate(fmt.format(v[0]), (u, v[2]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    a.set_title(t); a.set_ylabel(yl); a.set_xticks(range(3), L); a.grid(axis="y", color="#ececec", lw=.7, zorder=0); a.set_axisbelow(True); a.tick_params(length=0)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=8.5); [fig.savefig(F / f"perlayer.{e}", dpi=90, bbox_inches="tight") for e in ("pdf", "png")]
