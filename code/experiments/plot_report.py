"""Figures of results_PDF/abstract_sentence_report_{perlayer,joint}training.pdf.   python plot_report.py perlayer|joint -> report/figs_{model}/"""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from matplotlib.colors import LinearSegmentedColormap
MD = sys.argv[1]; C = Path(__file__).resolve().parents[2]; PR = C / __import__("os").environ.get("PROBES", "probes"); E = C / "results"; A = E / f"rep/{MD}_final"; F = C / f"report/figs_{MD}"; F.mkdir(parents=True, exist_ok=True)
LAY = int((C / f"results/{MD}_layer.txt").read_text()); ST = {"perlayer": "sep content", "joint": "joint content"}[MD]
ld = lambda f: torch.load(f, weights_only=False); rd = lambda f: list(csv.DictReader(open(f)))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
OUR, RND, WH = {"perlayer": "#257de0", "joint": "#d9591f"}[MD], "#b9b8b2", "#3a3a38"; DIV = LinearSegmentedColormap.from_list("d", ["#b3432f", "#f0a58f", "#efefef", "#84b9f3", "#0f4a96"])
def done(fig, n): fig.savefig(F / f"{n}.pdf", bbox_inches="tight"); fig.savefig(F / f"{n}.png", dpi=90, bbox_inches="tight"); plt.close(fig)
bare = lambda a: [s.set_visible(False) for s in a.spines.values()]

# 1 loss
fig, ax = plt.subplots(1, 4, figsize=(10, 2.5), constrained_layout=True)
L = json.load(open(PR / (f"perlayer_r64_l3/seed42/layer{LAY}.log.json" if MD == "perlayer" else "joint_r64_l0.5/seed42/joint.log.json")))
x = [q["iter"] for q in L]; wh = f"layer {LAY}" if MD == "perlayer" else "all 12 layers"
for a, k, t in zip(ax, ("pos", "words"), (f"Structure term, {wh}", f"Content-word term, {wh}")):
    a.plot(x, [q[f"val_{k}"] for q in L], color=OUR, lw=2, label="validation"); a.plot(x[1:], [q[f"train_{k}"] for q in L[1:]], color=OUR, lw=1.2, ls=":", label="training"); a.set_title(t); a.set_xlabel("training step"); a.set_ylim(0)
ax[0].legend(fontsize=7.5); z = [r for r in rd(E / "rep_choice.csv") if r["model"] == MD and r["layers"] != "all"]
for a, k, f, t, top in ((ax[2], "POS term", lambda v: 100 - 100 * v, "Structure, one layer alone (%)", 50), (ax[3], "word change", lambda v: 100 * v, "Content words, one layer (%)", 10)):
    a.plot(range(12), [f(float(r[k])) for r in z], color=OUR, lw=2, marker="o", ms=3); a.set_title(t); a.set_ylim(0, top); a.set_xlabel("layer that is swapped"); a.set_xticks(range(0, 12, 2))
done(fig, "loss")

# 2 priming against leakage; random = 20 draws; white dots = the two other training seeds
S = {(r["measure"], r["setup"]): r for r in rd(E / "st/stats.csv")}; I = {(r["measure"], r["setup"]): [float(r[k]) for k in ("mean", "low", "high")] for r in rd(E / "st/means.csv")}; X = rd(E / "st2/stats.csv") if (E / "st2/stats.csv").exists() else []
fig, ax = plt.subplots(1, 4, figsize=(10.4, 3.3), constrained_layout=True, gridspec_kw=dict(width_ratios=[3, 3, 1.15, 1.15]))
def bars(a, G, fmt, t, yl):
    for j, (k, lab, c) in enumerate((("random", "Random subspaces (mean and range of 20)", RND), (ST, "Trained subspace", OUR), ("whole activation", "Whole representation", WH))):
        for i, g in enumerate(G):
            v = [float(S[g, ST][q]) for q in ("random mean", "random min", "random max")] if k == "random" else I[g, k]; u = i + .28 * (j - 1)
            a.bar(u, v[0], .26, color=c, label=lab if i == 0 else None, zorder=2); a.plot([u, u], v[1:], color="#191919", lw=.9, zorder=3); top = v[2]
            if k == ST and X:
                s = [float(r["mean"]) for r in X if r["measure"] == g and r["setup"].startswith(ST)]; top = max([top, *s]); a.scatter([u - .07, u + .07], s, s=13, facecolor="white", edgecolor="#191919", lw=.8, zorder=4, label="Two more training seeds" if i == 0 else None)
            a.annotate(fmt.format(v[0]), (u, top), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    a.set_title(t); a.set_ylabel(yl); a.grid(axis="y", color="#ececec", lw=.7, zorder=0); a.set_axisbelow(True); a.tick_params(length=0)
bars(ax[0], ["classic AP", "classic DP", "classic GEN"], "{:.1f}", "A  Classic priming moved", "percentage points"); bars(ax[1], ["real AP", "real DP", "real GEN"], "{:.1f}", "B  Natural priming moved (own scale)", "percentage points"); [a.set_xticks(range(3), ["ACT/PAS", "DO/PO", "'s/of"]) for a in ax[:2]]
bars(ax[2], ["shift"], "{:.1f}", "C  Content-word shift", "points per word"); bars(ax[3], ["copy"], "{:.0f}", "D  Copying", "% of really reading B"); [(a.set_xticks([]), a.set_xlim(-.55, .55)) for a in ax[2:]]
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=8.5); done(fig, "main")

# 2b the two effects of the loss, held-out swaps, % of really reading B
def effects():
    """-> {(effect, subspace): [mean, low, high]} (bootstrap over swaps); random: [mean, min, max] of 20 draws"""
    Q = [ld(E / f"spec/effects_{i}.pt") for i in range(4)] + ([ld(E / "st2/effects_0.pt")] if (E / "st2/effects_0.pt").exists() else []); sw = Q[0]["swap"]; n = int(sw.max()) + 1; g = torch.Generator().manual_seed(0); w = torch.stack([torch.bincount(torch.randint(n, (n,), generator=g), minlength=n) for _ in range(2000)]).double(); by = lambda v: torch.zeros(n, dtype=torch.double).index_add_(0, sw, v.double()); O = {}; has = Q[0]["has"].double()
    for q in Q:
        assert (q["swap"] == sw).all()
        for k in q["pos"]:
            for nm, num, den, f in (("structure", q["pos"][k], q["posden"], lambda r: 100 - 100 * r), ("lexical", q["lex"][k], q["lex"]["real B"], lambda r: 100 * r), ("copying", q["copy"][k] * has, q["copy"]["real B"] * has, lambda r: 100 * r)): x, y = by(num), by(den); b = f((w @ x) / (w @ y)); O[nm, k] = [float(f(x.sum() / y.sum())), *torch.quantile(b, torch.tensor([.025, .975], dtype=torch.double)).tolist()]
    for nm in ("structure", "lexical", "copying"): r = [O[nm, f"random {q}"][0] for q in range(21, 41)]; O[nm, "random"] = [sum(r) / 20, min(r), max(r)]
    return O
O = effects(); csv.writer(open(E / "spec/effects.csv", "w")).writerows([("effect", "subspace", "mean", "low", "high"), *[(*k, *v) for k, v in O.items()]])
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5), constrained_layout=True, sharey=True, gridspec_kw=dict(width_ratios=[1, 2]))
for a, G, t in ((ax[0], [("structure", "the POS expected\nafter B")], "STRUCTURAL EFFECT\n(higher is better)"), (ax[1], [("lexical", "content-word term\nof the loss"), ("copying", "copying of B's own\ncontent words")], "LEXICAL EFFECT\n(lower is better)")):
    for j, (k, lab, c) in enumerate((("random", "Random subspaces (mean and range of 20)", RND), (ST, "Trained subspace", OUR), ("whole activation", "Whole representation", WH))):
        for i, (nm, _) in enumerate(G):
            v = O[nm, k]; u = i + .28 * (j - 1); a.bar(u, v[0], .26, color=c, label=lab if i == 0 else None, zorder=2); a.plot([u, u], v[1:], color="#191919", lw=.9, zorder=3); s = [O[nm, f"{ST} s{q}"][0] for q in (43, 44) if (nm, f"{ST} s{q}") in O] if k == ST else []
            if s: a.scatter([u - .06, u + .06], s, s=14, facecolor="white", edgecolor="#191919", lw=.8, zorder=4, label="Two more training seeds" if i == 0 else None)
            a.annotate(f"{v[0]:.0f}%", (u, max([v[2], *s])), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    a.set_title(t, fontweight="bold"); a.set_xticks(range(len(G)), [g[1] for g in G]); a.set_xlim(-.55, len(G) - .45); a.grid(axis="y", color="#ececec", lw=.7, zorder=0); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("% of really reading B"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=8); done(fig, "effects")

# 3 specificity, with numbers
Z = {}; [Z.update(ld(E / f"spec/align{i}.pt")["H"]) for i in range(4)]; N = ld(E / "spec/align0.pt")["names"]; m = len(N); off = ~np.eye(m, dtype=bool); RC = "real contexts (half against half)"; M = {k: np.array(v) for k, v in Z.items()}
own = np.diag; oth = lambda h: np.array([h[i][off[i]].mean() for i in range(m)])
fig, ax = plt.subplots(1, 3, figsize=(11, 4.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, .8]))
for a, k, t in zip(ax, (RC, ST), ("Real sentences (ceiling)", "Trained subspace, swapped")):
    h = M[k]; a.imshow(h, cmap=DIV, vmin=-.7, vmax=.7); a.set_title(t); a.set_xticks(range(m), N, rotation=90, fontsize=7); a.set_yticks(range(m), N, fontsize=7); a.tick_params(length=0); bare(a); a.set_xlabel("effect of real sentences with this structure")
    for i in range(m):
        b = int(h[i].argmax()); a.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="#191919", lw=.9))
        for j in range(m): a.text(j, i, f"{100 * h[i, j]:.0f}", ha="center", va="center", fontsize=5.6, fontweight="bold" if j == b else "normal", color="white" if abs(h[i, j]) > .45 else "#191919")
ax[0].set_ylabel("structure of the donor"); a = ax[2]; y = np.arange(m); r = np.array([own(M[f"random {g}"]) for g in range(21, 41)])
a.barh(y, r.max(0) - r.min(0), left=r.min(0), height=.55, color="#dddcd7", label="own structure, 20 random subspaces (range)"); a.scatter(oth(M[ST]), y, s=26, facecolor="white", edgecolor="#555555", zorder=3, label="other structures (mean), trained"); a.scatter(own(M[ST]), y, s=30, color=OUR, zorder=4, label="own structure, trained")
a.axvline(0, color="#c2c2c2", lw=.8); a.set_yticks(y, N, fontsize=7); a.set_ylim(m - .5, -.5); a.set_title("Own against other structures"); a.set_xlabel("similarity r"); a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.13)); done(fig, "align")

# 4 clusters
z = ld(A / "cluster.pt"); N4 = z["names"]; y = z["y"]; show = [k for k in ("active", "passive", "DO", "PO", "'s", "of") if k in N4]; fig, ax = plt.subplots(2, len(show), figsize=(9.4, 3.2), constrained_layout=True)
for i, w in enumerate(("context", "patched")):
    P = z["rank 64"][w]
    for a, s in zip(ax[i], show): q = y == N4.index(s); a.scatter(*P[~q].T, s=2, color="#d0d0d0", lw=0); a.scatter(*P[q].T, s=8, color=OUR, lw=0); a.set_xticks([]); a.set_yticks([]); bare(a); a.set_title(s if i == 0 else "")
    ax[i][0].set_ylabel({"context": "the sentence", "patched": "after the swap"}[w])
done(fig, "cluster")

# 5 words
z = ld(A / "prime_words.pt")
for src in ("classic", "real"):
    fig, ax = plt.subplots(3, 2, figsize=(9, 5.1), constrained_layout=True)
    for r_, f in enumerate(("AP", "DP", "GEN")):
        q = z[f, src]
        for t in (0, 1):
            a = ax[r_][t]; v = q["words"][t]; x = np.arange(len(v)); a.axhline(0, color="#c2c2c2", lw=.8)
            for j, (d, c, lab) in enumerate(((q["res"]["clean"][t], WH, "full priming"), (q["res"]["rank 64", "swap"][t], OUR, "moved by the trained subspace"), (q["res"]["random 64", "swap"][t], RND, "moved by one random subspace"))): a.bar(x + .27 * (j - 1), d.numpy()[:, :len(v)].mean(0), .25, color=c, label=lab)
            a.set_xticks(x, v); a.set_title({"AP": ("active", "passive"), "DP": ("DO", "PO"), "GEN": ("'s", "of")}[f][t] + " as next sentence")
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=8); fig.supylabel("change of log P of the word (nats)", fontsize=9, color="#555555"); done(fig, f"words_{src}")

# 6 steering, 21 structures
cen = lambda M: M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()
z = ld(A / "heat/classic.pt"); fig, ax = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True, sharey=True)
for a, k, t in zip(ax, ("prime", "steer: rank 64", "steer: random 64"), ("a real prime", "steering, trained subspace", "steering, random subspace")):
    h = cen(z["R"][k].mean(1)); q = np.abs(h).max(); im = a.imshow(h, cmap=DIV, vmin=-q, vmax=q); a.set_title(t); a.set_xticks(range(len(h)), z["names"], rotation=90, fontsize=6); a.set_yticks(range(len(h)), z["names"], fontsize=6); a.tick_params(length=0); bare(a); fig.colorbar(im, ax=a, shrink=.6).outline.set_visible(False)
ax[0].set_ylabel("prime / steering direction"); fig.supxlabel("structure of the next sentence", fontsize=9, color="#555555"); done(fig, "steer"); print(MD, sorted(p.name for p in F.glob("*.pdf")))
