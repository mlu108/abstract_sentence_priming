"""Figure and numbers of steering with clusters (steer_cluster.py)   python plot_steer_cluster.py   -> figs_joint/steer_cluster.pdf, results/steer_cluster/summary.csv
adv  = log P per word (POS) of held-out sentences of structure j: own direction minus the mean of the 7 other directions;   gen = % of written sentences with structure j.   95% intervals: bootstrap over the 48 contexts (gen: paired with no steering)"""
import csv, json, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
C = Path(__file__).resolve().parents[2]; O = C / "results/steer_cluster/points"; F = C / "report/figs_joint"; S8 = ["passive", "DO", "PO", "'s", "of", "modal", "perfect", "V PP"]; B = np.random.default_rng(0).integers(48, size=(10000, 48))
T = [torch.load(O / f"{i}.pt", weights_only=False) for i in range(9)]; Z = [np.load(O / f"has_{i}.npz") for i in range(9)]; N = T[0]["names"]; BA = ["layers 0-2", "layers 3-5", "layers 6-8", "layers 9-11"]
LAB = {0: "labels", 1: "clusters", 2: "natural clusters", 3: "noun clusters", 4: "random 1", 5: "random 2", 6: "random 3", 7: "labels, bands", 8: "clusters, bands"}
def H(i, st, b="all"): return np.stack([T[i]["R"][st, b, s].view(48, 12, 12).mean(2).numpy() for s in (S8 if i != 3 else T[3]["dirs"])])          # [direction, context, structure]
def adv(i, st, b="all"): h = H(i, st, b); return np.stack([h[j, :, N.index(s)] - np.delete(h[:, :, N.index(s)], j, 0).mean(0) for j, s in enumerate(S8)])          # [structure, context]
def gen(i, st, b="all"): return np.stack([100 * Z[i][f"{st}|{b}|{s}"][..., N.index(s)].mean(1) for s in S8])
none = np.stack([100 * Z[0]["0|none"][..., N.index(s)].mean(1) for s in S8]); ci = lambda v: np.percentile(v[B].mean(1), [2.5, 97.5]); rows = []
print("structure clusters:", T[1]["info"], "\ncosine with labels:", T[1]["cosine"], "\nnatural clusters:", T[2]["info"], T[2]["cosine"])
for i, st, b in [(i, st, "all") for i in (0, 1, 2, 4, 5, 6) for st in (2, 4, 6)] + [(i, 4, b) for i in (7, 8) for b in BA]:
    a, g = adv(i, st, b), gen(i, st, b)
    for n, v, d in (("adv", a, a), ("gen", g, g - none)):
        for j, s in enumerate([*S8, "mean"]): x, y = (v[j], d[j]) if s != "mean" else (v.mean(0), d.mean(0)); q = (y[B].mean(1)); rows.append(dict(arm=LAB[i], layers=b, strength=st, measure=n, structure=s, value=x.mean(), change=y.mean(), lo=np.percentile(q, 2.5), hi=np.percentile(q, 97.5), p=min(1, 2 * (min((q <= 0).sum(), (q >= 0).sum()) + 1) / 10001)))
get = lambda arm, m, st=4, b="all": [next(r for r in rows if (r["arm"], r["measure"], r["strength"], r["layers"], r["structure"]) == (arm, m, st, b, s)) for s in [*S8, "mean"]]
for m in ("adv", "gen"):
    print(f"\n### {m}: ", *[f"{s:>8}" for s in [*S8, "mean"]]); m == "gen" and print(f"{'no steering':26}", *[f"{v:8.2f}" for v in [*none.mean(1), none.mean()]])
    for arm in ("labels", "clusters", "natural clusters", "random 1", "random 2", "random 3"):
        for st in (2, 4, 6): r = get(arm, m, st); h = sorted(range(8), key=lambda k: r[k]["p"]); c, sig = 0, {}; [sig.__setitem__(k, (c := max(c, r[k]["p"] * (8 - z)))) for z, k in enumerate(h)]; print(f"{arm + ' x' + str(st):26}", *[f"{q['value']:7.2f}{'*' if k == 8 and q['p'] < .05 or k < 8 and sig[k] < .05 else ' '}" for k, q in enumerate(r)], f" mean [{r[-1]['lo']:+.2f}, {r[-1]['hi']:+.2f}]")
    for i in (7, 8):
        for b in BA: r = get(LAB[i], m, 4, b); print(f"{LAB[i].split(',')[0] + ' ' + b:26}", *[f"{q['value']:7.2f} " for q in r], f" mean [{r[-1]['lo']:+.2f}, {r[-1]['hi']:+.2f}]")
for i, j in ((1, 0), (1, 4), (1, 5), (1, 6), (2, 0), (2, 1)): [print(f"{LAB[i]} minus {LAB[j]} x{st}: adv", f"{d.mean():+.3f}", ci(d).round(3), "| gen", f"{g.mean():+.2f}", ci(g).round(2)) for st in (2, 4, 6) for d, g in [((adv(i, st) - adv(j, st)).mean(0), (gen(i, st) - gen(j, st)).mean(0))]]
J = [N.index(s) for s in S8]; print("\nraises itself most among the 8 (row rank 1) x4:", {LAB[i]: int(sum(H(i, 4).mean(1)[j, J].argmax() == j for j in range(8))) for i in (0, 1, 2, 4, 5, 6)}, "| raised most by its own direction:", {LAB[i]: int(sum(H(i, 4).mean(1)[:, J[j]].argmax() == j for j in range(8))) for i in (0, 1, 2, 4, 5, 6)})
print("how much the structure depends on the direction (SD over directions of log P, mean over the 8 structures) x4:", {LAB[i]: round(float(H(i, 4).mean(1)[:, J].std(0).mean()), 3) for i in (0, 1, 2, 3, 4)})
print("log P per token of the text:", {LAB[i]: {st: round(float(np.mean([T[i]["F"][k].mean() for k in T[i]["F"] if k[0] == st])), 2) for st in sorted({k[0] for k in T[i]["F"]})} for i in range(7)})
NO = {"monk": "monk hat queen", "pilot": "pilot letter nurse", "farmer": "farmer horse boy", "doctor": "doctor key guard", "artist": "artist painting judge", "soldier": "soldier rifle widow", "teacher": "teacher book student", "chef": "chef knife waiter"}; G = [json.loads(l) for l in open(O / "gen_3.jsonl")] if (O / "gen_3.jsonl").exists() else []; has = lambda t, k: bool(re.search(r"\b(" + "|".join(NO[k].split()) + r")s?\b", t.lower()))
for st in (2, 4, 6) if G else (): own = [has(g["text"], g["dir"].split("|")[1]) for g in G if g["strength"] == st]; oth = [has(g["text"], k) for g in G if g["strength"] == st for k in NO if k != g["dir"].split("|")[1]]; print(f"noun clusters x{st}: texts with one of the cluster's own nouns {100 * np.mean(own):.1f}%, of another cluster {100 * np.mean(oth):.1f}%; without steering {100 * np.mean([has(g['text'], k) for g in G if g['strength'] == 0 for k in NO]):.1f}%")
print("noun clusters, written structure x4, mean over the 8 noun directions:", {s: round(float(np.mean([100 * Z[3][f"4|all|{d}"][..., N.index(s)].mean() for d in T[3]["dirs"]])), 1) for s in S8})
w = csv.DictWriter(open(O.parent / "summary.csv", "w"), rows[0]); w.writeheader(); w.writerows(rows)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555", "text.color": "#191919", "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False})
fig = plt.figure(figsize=(10, 6), constrained_layout=True); gs = fig.add_gridspec(2, 3); ax = [fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])]; x = np.arange(9); K = dict(labels="#257de0", clusters="#d9591f")
for a, m, t, yl in ((ax[0], "adv", "A  Probability of the structure", "log P per word,\nown minus other directions"), (ax[1], "gen", "B  What the model writes", "% of written sentences")):
    r = np.array([[q["value"] for q in get(f"random {k}", m)] for k in (1, 2, 3)]); a.bar(x - .27, r.mean(0), .25, color="#b9b7b0", label="clusters, random subspaces (mean and range of 3)"); a.vlines(x - .27, r.min(0), r.max(0), color="#191919", lw=.9)
    for k, arm in enumerate(("labels", "clusters")): q = get(arm, m); v = np.array([z["value"] for z in q]); c = np.array([z["change"] for z in q]); a.bar(x + .27 * k, v, .25, color=K[arm], label={"labels": "labelled natural sentences", "clusters": "clusters without labels"}[arm] + ", trained subspace"); a.vlines(x + .27 * k, v - c + [z["lo"] for z in q], v - c + [z["hi"] for z in q], color="#191919", lw=.9)
    if m == "gen": a.plot([], []); [a.plot([i - .42, i + .42], [v, v], color="#191919", lw=1.3, ls="--", label="no steering" if i == 0 else None) for i, v in enumerate([*none.mean(1), none.mean()])]
    a.set_xticks(x, [*S8, "mean"]); a.set_title(t + " (strength 4)"); a.set_ylabel(yl); a.axhline(0, color="#777777", lw=.8)
for a, m, t in ((ax[2], "adv", "C  Steering only 3 layers"), (ax[3], "gen", "D  Steering only 3 layers")):
    for i, arm in ((7, "labels"), (8, "clusters")): q = [get(LAB[i], m, 4, b)[-1] for b in BA]; a.errorbar(np.arange(4) + (.05 if i == 8 else -.05), [z["value"] for z in q], [[z["change"] - z["lo"] for z in q], [z["hi"] - z["change"] for z in q]], color=K[arm], lw=2, marker="o", ms=5, elinewidth=1)
    if m == "gen": a.axhline(none.mean(), color="#191919", lw=1.3, ls="--")
    else: a.axhline(0, color="#777777", lw=.8)
    a.set_xticks(range(4), ["0–2", "3–5", "6–8", "9–11"]); a.set_xlabel("steered layers"); a.set_title(t + ", mean of 8")
[(a.grid(axis="y", color="#ececec", lw=.7), a.set_axisbelow(True), a.tick_params(length=0)) for a in ax]; h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=2, fontsize=8.5); [fig.savefig(F / f"steer_cluster.{e}", dpi=100, bbox_inches="tight") for e in ("pdf", "png")]
