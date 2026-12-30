"""Table of Section 2.5: every rank and lambda on the validation swaps, and priming moved in points -> printed"""
import csv, glob, torch
V, P = {}, {}
for f in sorted(glob.glob("results/cw/content_*.csv")):
    for r in csv.DictReader(open(f)):
        if r["part"] == "val": V[r["subspace"]] = (float(r["POS explained"]), float(r["content change"]), float(r["sum"]))
for f in glob.glob("results/cw/abs_prime_*.pt"):
    for (fam, src, k), v in torch.load(f, weights_only=False).items(): P[k, src, fam] = v["points"][0]
print(f"{'setting':22} structural %  lexical %  score | classic AP    DP   GEN | natural AP    DP   GEN")
for k, (a, b, s) in V.items():
    if not k.startswith("OLD"): print(f"{k:22} {a:12.0f} {b:10.0f} {s:6.3f} | " + " | ".join(" ".join(f"{P[k, src, f]:9.1f}" if f == "AP" else f"{P[k, src, f]:5.1f}" for f in ("AP", "DP", "GEN")) for src in ("classic", "real")))
