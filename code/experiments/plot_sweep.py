"""Sweep of lambda (weight of the lexical effect), rank 64: is there a trade-off, and a line after which more structure is mostly copying?   python plot_sweep.py -> results/lam/sweep.csv, report/figs_{model}/sweep.{pdf,png}
Price of a step to the next smaller lambda = extra copying of B's content words / extra structural effect, both in % of really reading B. The line: the price goes above 1 (fixed before the new lambda values were run, but after the results of 1, 3, 5, 10 / 0.5, 1, 2 were known)."""
import csv, glob
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
C = Path(__file__).resolve().parents[2]; E = C / "results"; ld = lambda f: torch.load(f, weights_only=False); G = torch.Generator().manual_seed(0); QT = torch.tensor([.025, .975], dtype=torch.double)
Q = [ld(E / f"lam/effects_{i}.pt") for i in range(4)]; sw = Q[0]["swap"]; n = int(sw.max()) + 1; W = torch.stack([torch.bincount(torch.randint(n, (n,), generator=G), minlength=n) for _ in range(4000)]).double(); by = lambda v: torch.zeros(n, dtype=torch.double).index_add_(0, sw, v.double()); has = Q[0]["has"].double(); O = {}
for q in Q:
    assert (q["swap"] == sw).all()
    for k in q["pos"]:
        if k == "real B": continue
        for nm, x, y, f in (("structure", by(q["pos"][k]), by(q["posden"]), lambda r: 100 - 100 * r), ("lexical", by(q["lex"][k]), by(q["lex"]["real B"]), lambda r: 100 * r), ("copying", by(q["copy"][k] * has), by(q["copy"]["real B"] * has), lambda r: 100 * r)): O[k, nm] = (float(f(x.sum() / y.sum())), f((W @ x) / (W @ y)))
P = {}
for f in glob.glob(str(E / "lam/abs_prime_*.pt")):
    for k, v in ld(f).items(): P[k] = v["points"][0]
RN = {(r["effect"]): float(r["mean"]) for r in csv.DictReader(open(E / "spec/effects.csv")) if r["subspace"] == "random"}; ST = {r["measure"]: float(r["random mean"]) for r in csv.DictReader(open(E / "st/stats.csv"))}
KEYS = [(s, f) for s in ("classic", "real") for f in ("AP", "DP", "GEN")]; rows, lines = [], {}; ci = lambda b: torch.quantile(b, QT).tolist()
for md in ("sep", "joint"):
    L = sorted((float(k[0].split()[1]) for k in O if k[0].startswith(md) and k[1] == "structure"), reverse=True); name = lambda l: next(k for k, _ in O if k.startswith(md) and float(k.split()[1]) == l); prev, lines[md] = None, None
    for l in L:
        k = name(l); v = [O[k, m] for m in ("structure", "lexical", "copying")]; price = (None, None, None)
        if prev:
            ds, dc = v[0][0] - prev[0][0], v[2][0] - prev[2][0]; bs, bc = v[0][1] - prev[0][1], v[2][1] - prev[2][1]; price = (dc / ds if ds > 0 else float("inf"), float((bc > bs).double().mean()), ds)
            if price[0] > 1 and lines[md] is None: lines[md] = (last, l)
        rows.append([md, l, *[x for q in v for x in (q[0], *ci(q[1]))], price[0], price[1], *[P[f, s, k] for s, f in KEYS]]); prev, last = v, l
csv.writer(open(E / "lam/sweep.csv", "w")).writerows([("training", "lambda", "structure", "lo", "hi", "lexical", "lo", "hi", "copying", "lo", "hi", "price of the step", "share of bootstraps with price > 1", *[f"{s} {f}" for s, f in KEYS]), *rows])
for r in rows: print(f"{r[0]:6} lambda {r[1]:<5} structure {r[2]:5.1f} [{r[3]:.0f}, {r[4]:.0f}]  lexical {r[5]:5.1f}  copying {r[8]:5.1f} [{r[9]:.0f}, {r[10]:.0f}]  price {'-' if r[11] is None else f'{r[11]:.2f} (P>1: {r[12]:.2f})'}  priming " + " ".join(f"{x:.1f}" for x in r[13:]))
print("line between", lines, "random", RN)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
for md, folder, col, chosen in (("sep", "figs_perlayer", "#257de0", 3), ("joint", "figs_joint", "#d9591f", .5)):
    F = C / "report" / folder; F.mkdir(parents=True, exist_ok=True); R = [r for r in rows if r[0] == md]; x = range(len(R)); lab = [f"{r[1]:g}" for r in R]; ch = next(i for i, r in enumerate(R) if r[1] == chosen); cut = next((i for i, r in enumerate(R) if lines[md] and r[1] == lines[md][1]), None)
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 6.4), constrained_layout=True); ax = ax.flat
    def deco(a):
        a.set_xticks(x, lab); a.set_xlabel("λ  (weaker penalty →)"); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.axvline(ch, color="#c2c2c2", lw=1, ls=":", zorder=0)
        if cut is not None: a.axvspan(cut - .5, len(R) - .5, color="#f4e3da", zorder=0, lw=0)
        a.set_xlim(-.5, len(R) - .5)
    a = ax[0]
    for i, c, t in ((2, col, "structural effect"), (8, "#3a3a38", "copying of content words"), (5, "#9a9890", "content-word term")): a.plot(x, [r[i] for r in R], color=c, lw=2, marker="o", ms=4, label=t, ls="-" if i != 5 else "--"); a.fill_between(x, [r[i + 1] for r in R], [r[i + 2] for r in R], color=c, alpha=.15, lw=0)
    a.set_ylim(0, 100); a.set_ylabel("% of really reading B"); a.set_title("A  The two effects"); a.legend(fontsize=7.5, loc="upper left"); deco(a)
    a = ax[1]; a.plot([r[8] for r in R], [r[2] for r in R], color=col, lw=1.5, marker="o", ms=5); a.scatter([RN["copying"]], [RN["structure"]], marker="x", color="#777777", s=35, label="random subspaces"); a.scatter([R[ch][8]], [R[ch][2]], s=110, facecolor="none", edgecolor="#191919", lw=1.2, zorder=4, label="this report")
    [a.annotate(f"{r[1]:g}", (r[8], r[2]), xytext=(5, -9), textcoords="offset points", fontsize=7.5) for r in R]; a.set_xlabel("copying of content words (%)"); a.set_ylabel("structural effect (%)"); a.set_title("B  The trade-off (numbers: λ)"); a.grid(color="#ececec", lw=.7); a.set_axisbelow(True); a.legend(fontsize=7.5, loc="lower right"); a.set_xlim(0); a.set_ylim(0, 100)
    for a, src, t in ((ax[2], "real", "C  Natural priming moved, minus random"), (ax[3], "classic", "D  Classic priming moved, minus random (own scale)")):
        for f, c, lb in zip(("AP", "DP", "GEN"), (col, "#3a3a38", "#8f8d86"), ("ACT/PAS", "DO/PO", "'s/of")): j = 13 + KEYS.index((src, f)); a.plot(x, [r[j] - ST[f"{src} {f}"] for r in R], color=c, lw=2, marker="o", ms=4, label=lb)
        a.axhline(0, color="#777777", lw=1, ls="--"); a.set_ylabel("points above random"); a.set_title(t); a.legend(fontsize=7.5, loc="upper left"); deco(a)
    for e in ("pdf", "png"): fig.savefig(F / f"sweep.{e}", bbox_inches="tight", dpi=90)
    plt.close(fig)
