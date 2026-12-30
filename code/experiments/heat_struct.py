# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Heatmap: prime structure x next-sentence structure, from ONE real prime each, either as the actual context ("prime") or ONLY through the subspace.

    H3_END=2 python heat_struct.py --source classic|natural [--smoke]        -> results/heat/{source}.pt, heat_{source}.pdf, heat_{source}.csv
Context = a neutral treebank sentence (none of the structures). subspace: its values inside the subspace are set to those of the prime (nearest token, all 12 layers).
Score: log P of the complete next sentence of each of the 21 structures (template targets, other nouns and verbs than the classic primes) minus the same with the neutral context alone; centred by row and column.
natural primes = treebank sentences whose main clause has the structure, never used in training. diagonal advantage = own structure minus the others (after centring); order = correlation with the "prime" heatmap.
"""
import argparse, csv, random, time
import numpy as np, torch
import end_parts
from alllayers import Patch
from inventory import NAMES, natural_sentences, template
from prep_struct import tools
from steer import CODE
RUNS = ["five", "token", "token_eq", "struct"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", default="classic"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda"; assert end_parts.MODE == 2; torch.set_grad_enabled(False)
    model, D, _ = tools(dev); P = Patch(model, D.ids, dev); nl = model.cfg.n_layers; nat, _, neu = natural_sentences(D.ids); src = {"natural": nat, "classic": {s: [" ".join(template(s, 0, i)) for i in range(100)] for s in NAMES}}[a.source]; names = [s for s in NAMES if s in src]; n = 6 if a.smoke else 60; C = random.Random(2).sample(neu, n)
    load = lambda r: torch.stack([torch.load(CODE / f"results/{r}/results_sweep/layer{l}_natural_seed42/trained.pt")["U"]["natural"] for l in range(nl)]).to(dev); S = {r: load(r) for r in RUNS}; S["PCA"] = torch.load(CODE / "runs_rank32/pca/results_alllayers/train_natural_r32_seed42/trained.pt")["U"]["natural"].to(dev); S["random"] = torch.linalg.qr(torch.randn(nl, 768, 32, generator=torch.Generator().manual_seed(21)))[0].to(dev); S["whole activation"] = None
    T = [[D.ids(" " + " ".join(template(s, 1, i))) for s in names] for i in range(n)]; pr = lambda s, i: P.ctx(src[s][(7 * i + 3) % len(src[s])])
    base = P.score([(P.ctx(C[i]), None, t) for i in range(n) for t in T[i]]).view(n, -1); R = {"prime": torch.stack([P.score([(pr(s, i), None, t) for i in range(n) for t in T[i]]).view(n, -1) for s in names])}
    for k, u in S.items(): U = {l: None if u is None else u[l] for l in range(nl)}; R[k] = torch.stack([P.score([(P.ctx(C[i]), pr(s, i)[2], t) for i in range(n) for t in T[i]], U).view(n, -1) for s in names]); print(k, f"{time.time() - t0:.0f}s", flush=True)
    R = {k: (v - base).double().numpy() for k, v in R.items()}; cen = lambda M: M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean(); m = len(names); off = ~np.eye(m, dtype=bool); rng = np.random.default_rng(0); I = [rng.integers(0, n, n) for _ in range(400)]; adv = lambda M: np.diag(cen(M)).mean() - cen(M)[off].mean(); ref = cen(R["prime"].mean(1)); rows = []
    print(f"\n[{a.source} primes] {m} structures, {n} items; chance for 'own best' {100 / m:.0f}%")
    for k, v in R.items():
        M = v.mean(1); c = cen(M); b = np.percentile([adv(v[:, i].mean(1)) for i in I], [2.5, 97.5]); rows.append((k, adv(M), *b, 100 * (c.argmax(1) == np.arange(m)).mean(), np.corrcoef(c[off], ref[off])[0, 1], c.std() / ref.std())); print(f"  {k:18} diagonal advantage {rows[-1][1]:+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]   own structure best {rows[-1][4]:3.0f}%   off-diagonal like prime r {rows[-1][5]:+.2f}   size {rows[-1][6]:.2f}")
    o = CODE / "results/heat"; o.mkdir(parents=True, exist_ok=True); o2 = "smoke_" if a.smoke else ""; torch.save(dict(R=R, names=names), o / f"{o2}{a.source}.pt"); csv.writer(open(o / f"{o2}heat_{a.source}.csv", "w")).writerows([("subspace", "diagonal advantage", "lo", "hi", "own best %", "r with prime", "size"), *rows])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = ["prime", "struct", "token_eq", "PCA", "whole activation", "random"]; fig, ax = plt.subplots(2, 3, figsize=(17, 12), constrained_layout=True, sharex=True, sharey=True)
    for x, k in zip(ax.flat, show): c = cen(R[k].mean(1)); q = np.abs(c).max(); im = x.imshow(c, cmap="PuOr", vmin=-q, vmax=q); x.set_title({"prime": "the prime itself as context"}.get(k, f"only the subspace: {k}"), fontsize=11); fig.colorbar(im, ax=x, shrink=.6); x.set_xticks(range(m), names, rotation=90, fontsize=8); x.set_yticks(range(m), names, fontsize=8)
    fig.supxlabel("structure of the next sentence"); fig.supylabel("structure of the prime"); fig.savefig(o / f"{o2}heat_{a.source}.pdf"); fig.savefig(o / f"{o2}heat_{a.source}.png", dpi=80); print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
