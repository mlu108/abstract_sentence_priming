"""Figure for prime_positions.py: one PNG per construction.   python code/experiments/positions_plot.py [results/sec44/prime_positions.pt]  -> <file>_<AP|DP|GEN>.png

Left: only ONE token of the prime swapped. Right: a part of the prime swapped. Bars: donor effect in % of priming (see positions_report.py); thin lines: 95% intervals
over target items. Needs the same-structure donor for the one-token swaps (--pos-same or --full).
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from positions_report import NAMES, ROOT, Fam, load                                   # noqa: E402
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"; COL = {"trained": "#257de0", "random": "#f47230", "whole": "#00b894"}
SERIES = [("trained", "trained subspace"), ("random", "random subspaces (mean)"), ("whole", "whole representation")]
PARTS = [("all", "every\ntoken"), ("only_marker", "marker\ntokens"), ("only_verb", "verb\ntoken"), ("only_rest", "nouns, the/a,\nadjectives"), ("only_period", "final\nperiod"), ("shuffle", "random\norder"), ("mean", "donor's\naverage")]


def main():
    paths = [Path(q) for q in sys.argv[1:]] or [ROOT / "results/sec44/prime_positions.pt"]; path = paths[0]; D = load(paths)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
    for f in [k for k in D if k in NAMES]:
        F = Fam(D[f]); sub = {"trained": [s for s in F.subs if s.startswith("trained")][:1], "whole": ["whole"]}; nmin = int(F.n.min())
        few = [s for s in F.subs if any(k[0] == s and k[1] == "same" and k[2].startswith("one:") for k in F.res if k != "clean")]; nr = len([s for s in few if s.startswith("random")]), len([s for s in F.subs if s.startswith("random")])
        def val(kind, fn, pos):
            """mean over the subspaces of a kind (random: all draws that were run)"""
            S = [s for s in F.subs if s.startswith(kind) and (not pos or s in few)]; E = [F.pct(F.donor(*fn(s))) for s in S]; return tuple(sum(e[i] for e in E) / len(E) for i in range(3))
        parts = [(c, n) for c, n in PARTS if val("trained", lambda s: (F.get(s, "swap", c), F.get(s, "same", c)), False)[0] == val("trained", lambda s: (F.get(s, "swap", c), F.get(s, "same", c)), False)[0]]      # a construction without such tokens: no bar
        fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [nmin - 1, len(parts) + 1]}, facecolor="white"); w = .26
        def bars(a, X, fn, pos):
            for j, (kind, _) in enumerate(SERIES):
                for i, x in enumerate(X):
                    e = val(kind, lambda s: fn(s, x), pos); c = i + (j - 1) * w
                    a.bar(c, e[0], w - .04, color=COL[kind], zorder=3); a.plot([c, c], [e[1], e[2]], color=INK, lw=.8, zorder=4)
                    if kind == "trained": a.text(c, max(e[2], 0) + 2, f"{e[0] + 0:.0f}".replace("-0", "0") if abs(e[0]) < .5 else f"{e[0]:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
            a.axhline(0, color=INK2, lw=.8, zorder=2); a.grid(axis="y", color=GRID, lw=.8, zorder=0); a.set_axisbelow(True); a.tick_params(length=0); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
        ds = list(range(nmin - 2, -1, -1)); bars(ax[0], ds, lambda s, d: (F.from_end(s, "swap", "one", d), F.from_end(s, "same", "one", d)), True)
        ax[0].set_xticks(range(len(ds))); ax[0].set_xticklabels([F.label(d=d).replace("/", "\n") for d in ds]); ax[0].set_ylabel("donor effect, % of the priming effect")
        f0, f1 = F.meta["forms"]; ax[0].set_title(f"Only ONE token of the prime is swapped\n(labels: what the {f0} prime / the {f1} prime has at that token)", loc="left", fontsize=10.5, color=INK)
        bars(ax[1], [c for c, _ in parts], lambda s, c: (F.get(s, "swap", c), F.get(s, "same", c)), False); ax[1].set_xticks(range(len(parts))); ax[1].set_xticklabels([n for _, n in parts]); ax[1].set_title("A PART of the prime is swapped, or the donor's tokens are moved", loc="left", fontsize=10.5, color=INK)
        lo = min(a.get_ylim()[0] for a in ax); hi = max(a.get_ylim()[1] for a in ax); [a.set_ylim(lo, hi + 4) for a in ax]
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k, _ in SERIES], labels=[n for _, n in SERIES], loc="upper left", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.005, .945))
        fig.suptitle(f"{NAMES[f]}, classic primes, GPT-2 small: where in the prime does the donor's structure come in?   ({len(F.n)} prime-target pairs, {len(F.ids)} target items; random subspaces: {nr[0]} left, {nr[1]} right)", x=.01, ha="left", fontsize=12, color=INK, y=.985)
        fig.tight_layout(rect=(0, 0, 1, .89)); out = path.with_name(f"{path.stem}_{f}.png"); fig.savefig(out, dpi=150, facecolor="white"); plt.close(fig); print("saved", out)


if __name__ == "__main__": main()
