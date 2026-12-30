"""All numbers of the two reports.   python numbers_report.py perlayer|joint"""
import csv, sys, numpy as np, torch
MD = sys.argv[1]; E = "results"; ST = {"perlayer": "sep content", "joint": "joint content"}[MD]; ld = lambda f: torch.load(f, weights_only=False); rd = lambda f: list(csv.DictReader(open(f))); g = torch.Generator().manual_seed(0)
def ci(num, den=None):
    num = num.double(); n = len(num); B = torch.randint(n, (2000, n), generator=g); f = (lambda i: num[i].mean(-1)) if den is None else (lambda i: 100 * num[i].mean(-1) / den[i].double().mean(-1))
    lo, hi = torch.quantile(f(B), torch.tensor([.025, .975], dtype=torch.double)).tolist(); p = float(f(torch.arange(n))); return f"{p:+.2f}[{lo:+.2f},{hi:+.2f}]" if den is None else f"{p:.0f}%[{lo:.0f},{hi:.0f}]"
W = ["final"] + (["finalL"] if MD == "perlayer" else [])
for w in W + ["finals"]:
    print(f"\n### {w}: leak"); D = {}
    for r in rd(f"{E}/rep/{MD}_{w}/lex_leak.csv"): D.setdefault((r["part"], r["subspace"]), []).append(f"{r['measure']} {float(r['value']):.1f}")
    [print("  ", *k, v) for k, v in D.items() if w != "finals" or k[0] == "seen"]
    print("### equal prime: other / same"); [print("  ", r[0], f"{r[1]:20}", *(f"{float(v):.0f}" for v in r[2:8])) for r in list(csv.reader(open(f"{E}/rep/{MD}_{w}/equal_prime.csv")))[1:]]
for w in W:
    print(f"\n### {w}: cluster"); [print("  ", r[0], *(f"{float(v):.2f}" for v in r[1:])) for r in list(csv.reader(open(f"{E}/rep/{MD}_{w}/cluster.csv")))[1:]]
    z = ld(f"{E}/rep/{MD}_{w}/prime_words.pt"); print("### words")
    for src in ("classic", "real"):
        for f, t, k in (("AP", 1, "is"), ("AP", 1, "killed"), ("AP", 1, "by"), ("DP", 1, "to"), ("DP", 0, "a"), ("GEN", 0, "'s"), ("GEN", 1, "of")):
            q = z[f, src]; j = q["words"][t].index(k); c = q["res"]["clean"][t][:, j]; print("  ", src, f, k, ci(c), "|", " | ".join(s + " " + ci(q["res"][s, "swap"][t][:, j], c if src == "classic" else None) for s in ("rank 64", "random 64", "random 64, draw 22", "random 64, draw 23", "whole activation")))
    R = {}; [R.update(ld(f"{E}/rep/{MD}_{w}/steer/{i}.pt")["R"]) for i in (0, 1, 3, 4)]; N = ld(f"{E}/rep/{MD}_{w}/steer/1.pt")["names"]; print("### steer POS sequence x2")
    for i, s in enumerate(N): own = lambda x: x.view(48, 12, -1)[:, i].mean(1); print("  ", f"{s:10}", " | ".join(f"{k} {ci(own(R[k, 2, s]))}" for k in ("rank 64", "rank 64 shuffled", "random 64", "PCA 64")), "| prime", ci(own(R["real prime", s])))
    for src in ("classic", "natural"): print("### steer 21", src); [print("  ", r["subspace"], *(f"{float(r[k]):.2f}" for k in ("diagonal advantage", "lo", "hi", "own best %", "r with prime", "size"))) for r in rd(f"{E}/rep/{MD}_{w}/heat/heat_{src}.csv")]
print("\n### frames"); [print("  ", k, {s: v[0] for s, v in d.items()}) for k, d in ld(f"{E}/rep/{MD}_final/gen_frames.pt").items()]
def spec(H):
    h = np.array(H); m = len(h); off = ~np.eye(m, dtype=bool); d = np.diag(h); return h, d, np.array([h[i][off[i]].mean() for i in range(m)]), np.array([(h[i] > h[i, i]).sum() + 1 for i in range(m)])
Z = {}; [Z.update(ld(f"{E}/spec/align{i}.pt")["H"]) for i in range(4)]; N = ld(f"{E}/spec/align0.pt")["names"]; rng = np.random.default_rng(0); ref = np.array(Z["real contexts (half against half)"]); off = ~np.eye(len(N), dtype=bool); RR = []
print("\n### specificity: own r | others r | gap | own best (n) | mean rank of own (chance 6.5) | r of the off-diagonal pattern with real contexts | permutation p of the gap")
for k, H in Z.items():
    h, d, o, rk = spec(H); m = len(h); gap = (d - o).mean(); e = [(lambda s: s / m - (h.sum() - s) / (m * m - m))(h[np.arange(m), rng.permutation(m)].sum()) for _ in range(5000)]; row = (d.mean(), o.mean(), gap, (rk == 1).sum(), rk.mean(), np.corrcoef(h[off], ref[off])[0, 1], (1 + sum(v >= gap for v in e)) / 5001)
    if k.startswith("random"): RR.append(row)
    else: print(f"  {k:34}", *(f"{v:.3f}" for v in row))
RR = np.array(RR); print("  20 random: mean", RR.mean(0).round(3), "min", RR.min(0).round(3), "max", RR.max(0).round(3)); h, d, o, rk = spec(Z[ST]); hr, dr, _, rr = spec(ref); rd_ = np.array([np.diag(np.array(Z[f"random {q}"])) for q in range(21, 41)])
for i, s in enumerate(N): print(f"  {s:10} trained own {d[i]:+.2f} others {o[i]:+.2f} rank {rk[i]} best={N[h[i].argmax()]:10} | real own {dr[i]:+.2f} rank {rr[i]} | random own {rd_[:, i].mean():+.2f} ({rd_[:, i].min():+.2f} to {rd_[:, i].max():+.2f}), draws below {(rd_[:, i] < d[i]).sum()}/20")
