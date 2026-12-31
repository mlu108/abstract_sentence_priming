"""Does steering one structure raise THAT structure the most? x = steering strength, y = change of log P, one colour per next-sentence structure.   python plot_cross.py   -> figs_joint/cross_{natural,classic}.pdf, results/rep/joint_final/cross/cross.csv
natural: directions and held-out test sentences from web text (steer_curve.py), log P of the POS per word, 12 structures.   classic: Figure 9 at every strength (steer_cross.py), log P of the complete sentence, 21 structures.
Interval of "own minus strongest other": bootstrap over contexts AND test sentences (natural), over items (classic); the rival is chosen anew in every draw."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
C = Path(__file__).resolve().parents[2]; E = C / "results/rep"; F = C / "report/figs_joint"; ld = lambda f: torch.load(f, weights_only=False); X = [0, 1, 2, 3, 4, 6, 8]; rng = np.random.default_rng(0); NB = 4000
SIX = ["active", "passive", "DO", "PO", "'s", "of"]; COL = dict(zip(SIX, ["#257de0", "#d9591f", "#2a9d6f", "#8a5cc2", "#c9a227", "#c2407a"]))
def natural(i): t = ld(E / f"{'joint' if i == 0 else 'perlayer'}_final/curve/{i}.pt"); N = t["names"]; return N, {x: np.stack([t["R"][x, s].view(48, 12, 12).numpy() for s in N]) for x in X[1:]}      # [direction, context, structure, sentence]
def classic(i): t = ld(E / f"joint_final/cross/{i}.pt"); N = [{"'s-genitive": "'s", "of-genitive": "of"}.get(s, s) for s in t["names"]]; return N, {x: t["R"][x].numpy()[..., None] for x in X[1:]}       # [direction, item, structure, 1]
BC, BS = rng.integers(48, size=(NB, 48)), rng.integers(12, size=(NB, 12, 12)); BI = rng.integers(60, size=(NB, 60))
def draws(v, kind):
    """v [context, structure, sentence] -> bootstrap means [draw, structure]"""
    if kind == "classic": return v[..., 0][BI].mean(1)
    w = np.zeros((NB, 48)); np.add.at(w, (np.arange(NB)[:, None], BC), 1 / 48); z = np.einsum("bc,cst->bst", w, v); return np.take_along_axis(z, BS, 2).mean(2)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False}); rows = []
for kind, load, yl in (("natural", natural, "change of log P (POS, per word)"), ("classic", classic, "change of log P (sentence)")):
    N, R = load(0); RN = [load(i)[1] for i in (1, 2, 3)]; M = {x: R[x].mean((1, 3)) for x in X[1:]}; fig, ax = plt.subplots(2, 3, figsize=(10, 6.2), constrained_layout=True, sharex=True)
    for a, s in zip(ax.flat, SIX):
        i = N.index(s); cur = lambda t: [0] + [M[x][i, N.index(t)] for x in X[1:]]
        for t in N:
            if t not in SIX: a.plot(X, cur(t), color="#bdbbb4", lw=.9, zorder=1)
        for t in SIX: a.plot(X, cur(t), color=COL[t], lw=3 if t == s else 1.4, marker="o", ms=5 if t == s else 3, zorder=3 if t == s else 2)
        a.axhline(0, color="#777777", lw=.9, ls="--"); a.set_title(f"steering: {s}", fontweight="bold", color="#191919"); a.set_xticks(X); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0); a.set_xlim(0, 11)
        vis = [v for t in N if t != "command" for v in cur(t)]; pad = .06 * (max(vis) - min(vis)); a.set_ylim(min(vis) - pad, max(vis) + pad)                  # natural: commands fall far below the others and would squeeze the panel
        lo, hi = a.get_ylim(); top = sorted(N, key=lambda t: -cur(t)[-1])[:3]; lab = sorted(dict.fromkeys(top + [s]), key=lambda t: cur(t)[-1]); y = -1e9                             # names: the three highest at strength 8, and the own structure
        for t in lab: y = max(cur(t)[-1], y + .062 * (hi - lo)); a.text(8.25, y, t, fontsize=8, va="center", fontweight="bold" if t == s else "normal")
    [a.set_xlabel("steering strength") for a in ax[-1]]; fig.supylabel(yl, fontsize=9, color="#555555"); h = [plt.Line2D([], [], color=COL[t], lw=2, marker="o", ms=4) for t in SIX] + [plt.Line2D([], [], color="#bdbbb4", lw=1.2)]; fig.legend(h, SIX + [f"{len(N) - 6} other structures"], loc="outside upper center", ncol=7, fontsize=8.5, title="structure of the next sentence", title_fontsize=8.5)
    [fig.savefig(F / f"cross_{kind}.{e}", dpi=100, bbox_inches="tight") for e in ("pdf", "png")]
    print(f"### {kind}: {len(N)} structures")
    for x in (2, 4, 8):
        for s in N:
            i = N.index(s); b = draws(R[x][i], kind); d = b[:, i] - np.delete(b, i, 1).max(1); m = M[x][i]; o = np.delete(m, i); on = np.delete(np.array(N), i); c = M[x][:, i]; rk = lambda v: int((v > v[i]).sum()) + 1; rr = [r[x].mean((1, 3)) for r in RN]
            rows.append(dict(kind=kind, strength=x, steered=s, own=m[i], rank=rk(m), rival=on[o.argmax()], rival_value=o.max(), diff=m[i] - o.max(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), rank_of_direction=rk(c), best_direction=N[c.argmax()], random_rank=np.mean([rk(q[i]) for q in rr]), random_own=np.mean([q[i, i] for q in rr])))
            r = rows[-1]; x == 4 and print(f"  {s:14} own {r['own']:+.2f} rank {r['rank']:2} | strongest other {r['rival']:14} {r['rival_value']:+.2f} | diff {r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | among directions rank {r['rank_of_direction']:2} (best {r['best_direction']}) | random rank {r['random_rank']:.1f} own {r['random_own']:+.2f}")
    for x in (2, 4, 8): q = [r for r in rows if r["kind"] == kind and r["strength"] == x]; print(f"strength {x}: raises itself most {sum(r['rank'] == 1 for r in q)}/{len(q)}, raised most by its own direction {sum(r['rank_of_direction'] == 1 for r in q)}/{len(q)}; random (first) {np.mean([sum((z[x].mean((1, 3))[i] > z[x].mean((1, 3))[i, i]).sum() == 0 for i in range(len(N))) for z in RN]):.1f}, chance {1:.0f}; six: ranks", {r["steered"]: (r["rank"], r["rival"]) for r in q if r["steered"] in SIX})
    print("own minus partner structure, one direction at a time (trained | 3 random)")
    for s, p in (("active", "passive"), ("passive", "active"), ("DO", "PO"), ("PO", "DO"), ("'s", "of"), ("of", "'s")):
        o = ""
        for x in (2, 4, 8): i, j = N.index(s), N.index(p); b = draws(R[x][i], kind); q = np.percentile(b[:, i] - b[:, j], [2.5, 97.5]); o += f" | x{x} own {M[x][i, i]:+.2f} partner {M[x][i, j]:+.2f} diff {M[x][i, i] - M[x][i, j]:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] random " + " ".join(f"{(z[x].mean((1, 3))[i, i] - z[x].mean((1, 3))[i, j]):+.2f}" for z in RN)
        print(f"  steering {s:8}{o}")
w = csv.DictWriter(open(E / "joint_final/cross/cross.csv", "w"), rows[0]); w.writeheader(); w.writerows(rows)
