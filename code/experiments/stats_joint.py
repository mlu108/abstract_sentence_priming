"""Joint against per-layer training, same items (appendix of the report) -> results/st/joint_perlayer.csv.   Paired bootstrap over items (swaps for leakage), 10000 times; Holm over the 9 measures. Overlap = mean squared cosine of the two subspaces of a layer (random: 64/768 = 8%)."""
import csv, glob, torch
from pathlib import Path
C = Path(__file__).resolve().parents[2]; PR = C / __import__("os").environ.get("PROBES", "probes"); E = C / "results"; g = torch.Generator().manual_seed(0); BN = 10000; ld = lambda f: torch.load(f, weights_only=False); J, P = "joint content", "sep content"; X = {}
for f in sorted(glob.glob(str(E / "st/abs_prime_*.pt"))):
    for (fm, s, k), v in ld(f).items():
        if k in (J, P): X.setdefault((s, fm), {})[k] = 100 * v["items"].double()
S = {("Natural " if s == "real" else "Classic ") + fm: (v[J], v[P], torch.ones(len(v[J]), dtype=torch.double)) for (s, fm), v in X.items()}
Q = [ld(E / f"spec/effects_{i}.pt") for i in range(4)]; sw = Q[0]["swap"]; n = int(sw.max()) + 1; h = Q[0]["has"].double(); by = lambda v: torch.zeros(n, dtype=torch.double).index_add_(0, sw, v.double()); get = lambda m, k: next(q[m][k] for q in Q if k in q[m])
S["Structural effect"] = (100 * by(Q[0]["posden"] - get("pos", J)), 100 * by(Q[0]["posden"] - get("pos", P)), by(Q[0]["posden"])); S["Content-word term"] = (100 * by(get("lex", J)), 100 * by(get("lex", P)), by(get("lex", "real B"))); S["Copying"] = (100 * by(get("copy", J) * h), 100 * by(get("copy", P) * h), by(get("copy", "real B") * h)); rows = []
for k, (a, b, d) in S.items(): w = torch.stack([torch.bincount(torch.randint(len(d), (len(d),), generator=g), minlength=len(d)) for _ in range(BN)]).double(); v = (w @ (a - b)) / (w @ d); q = torch.quantile(v, torch.tensor([.025, .975], dtype=torch.double)); rows.append([k, float(a.sum() / d.sum()), float(b.sum() / d.sum()), float((a - b).sum() / d.sum()), float(q[0]), float(q[1]), min(1, 2 * (min(int((v <= 0).sum()), int((v >= 0).sum())) + 1) / (BN + 1))])
c = 0
for i, r in enumerate(sorted(rows, key=lambda r: r[6])): c = max(c, min(1, r[6] * (len(rows) - i))); r.append(c)
csv.writer(open(E / "st/joint_perlayer.csv", "w")).writerows([("measure", "joint", "perlayer", "difference", "low", "high", "p", "p Holm"), *rows])
for r in rows: print(f"{r[0]:20} joint {r[1]:5.1f} per-layer {r[2]:5.1f} diff {r[3]:+5.1f} [{r[4]:+.1f}, {r[5]:+.1f}] Holm {r[7]:.4f}")
U = ld(PR / "joint_r64_l0.5/seed42/joint.pt")["U"]["natural"].cpu(); V = torch.stack([ld(PR / f"perlayer_r64_l3/seed42/layer{l}.pt")["U"]["natural"].cpu() for l in range(12)]); print("overlap % per layer", [round(100 * float((U[l].T @ V[l]).pow(2).sum() / 64)) for l in range(12)])
