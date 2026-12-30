# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Classic priming test with primes of EXACTLY equal token length in both forms.   H3_END=2 python equal_prime.py [--list]     -> results/equal_prime.{pt,csv}

The shorter form gets extra adjectives ("the very small fly"). Two versions, so that an adjective does not give the structure away:
  few    shorter form + d words, longer form unchanged           more   shorter form + d + 1 words, longer form + 1 word
The donor is another item of the same token length, so token t gets token t. Next sentences (targets) are the original ones, without adjectives. Measure as in alllayers.py (P_N).
"""
import argparse, csv, random
import torch
import end_parts
from alllayers import Patch
from prep_struct import tools
from sentence_priming import content, stem, stimuli, text
from steer import CODE
ADJ = {"AP": ("small", "big"), "DP": ("small", "young"), "GEN": ("nice", "poor")}                                # for the thing / for the other noun


def forms(f, x, more):
    """(shorter form, longer form) as texts; the number of words that is missing is filled in by equal()"""
    a, b = ADJ[f]; t = lambda p: text(p).replace(" an ", " a ") if any(z in text(p) for z in (f" an {a}", f" an {b}")) else text(p)
    def np(p, adj, very=False): d, n = p.rsplit(" ", 1); return f"{'a' if d == 'an' else d} {'very ' if very else ''}{adj} {n}"
    if f == "AP":
        s, v, o = x["ACT"][1], x["ACT"][2], x["ACT"][4]; act = lambda very, m: f"The {b + ' ' if m else ''}{s} {v} the {'very ' if very else ''}{a} {o}."; p = x["PAS"]; pas = f"The {a + ' ' if more else ''}{p[1]} {p[2]} the {p[4]}."; return [act(True, more), act(False, more)], pas
    if f == "DP": s, v, who, what = *(" ".join(x["DO"][:2]),), x["DO"][2], x["DO"][3], x["DO"][4]; return [f"{s} {v} {np(who, b) if more else who} {np(what, a)}."], f"{s} {v} {np(what, a) if more else what} to {who}."
    _, n, _, h, q = x["POS"]; return [f"The {b + ' ' if more else ''}{n}'s {a} {h} {q}."], f"The {a + ' ' if more else ''}{h} of the {n} {q}."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_grad_enabled(False); assert end_parts.MODE == 2; model, D, _ = tools(dev); P = Patch(model, D.ids, dev); nl = model.cfg.n_layers; X = stimuli(D); n = lambda s: len(D.ids(s)); E = {}
    for f in X:
        f0, f1, Q = X[f][:3]; E[f] = []
        for i, x in enumerate(Q):
            for more in (0, 1):
                S, l = forms(f, x, more); s = next((s for s in S if n(s) == n(l)), None)
                if s: E[f].append(dict(i=i, more=more, t=(s, l), n=n(l), c={stem(w) for w in content(*x[f0], *x[f1])}))
        print(f"[{f}] {len(Q)} items, equal length possible for {len({e['i'] for e in E[f]})}; lengths {sorted({e['n'] for e in E[f]})}"); [print("   ", " | ".join(e["t"])) for e in E[f][:4]]
    if a.list: return
    from heat_struct import RUNS
    ld = lambda p: torch.load(CODE / p)["U"]["natural"].to(dev); S = {r: torch.stack([ld(f"results/{r}/results_sweep/layer{l}_natural_seed42/trained.pt") for l in range(nl)]) for r in RUNS} | {"struct, joint": ld("results/struct/results_alllayers/train_natural_r32_seed42/trained.pt"), "PCA": ld("runs_rank32/pca/results_alllayers/train_natural_r32_seed42/trained.pt"), "random": torch.linalg.qr(torch.randn(nl, 768, 32, generator=torch.Generator().manual_seed(21)))[0].to(dev), "whole activation": None}; rows, units = [], {}
    for f in X:
        f0, f1, Q = X[f][:3]; rng = random.Random(0); J = []
        for i, y in enumerate(Q):
            cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [e for e in E[f] if not e["c"] & cy]
            for x in rng.sample(ok, min(6, len(ok))):
                z = [e for e in E[f] if e["i"] != x["i"] and e["n"] == x["n"] and e["more"] == x["more"]]
                if z: J.append((i, x, rng.choice(z), y))
        it = torch.tensor([j[0] for j in J]); g = lambda v: torch.stack([v[it == i].mean() for i in it.unique()])
        def meas(kind, U):
            A = P.score([(P.ctx(x["t"][k]), None if kind is None else P.ctx(z["t"][1 - k if kind == "swap" else k])[2], D.ids(" " + text(y[t]))) for k in (0, 1) for t in (f0, f1) for _, x, z, y in J], U).view(2, 2, -1); return torch.sigmoid(A[:, 1] - A[:, 0])
        c = meas(None, None); b = g(c[1] - c[0]); m = len(b); B = torch.randint(m, (4000, m), generator=torch.Generator().manual_seed(0)); ci = lambda v: (100 * float(v.mean() / b.mean()), *torch.quantile(100 * v[B].mean(1) / b[B].mean(1), torch.tensor([.025, .975])).tolist()); units[f, "effect"] = b
        print(f"\n[{f}] priming with equal-length primes {100 * float(b.mean()):+.1f} points, {m} items, {len(J)} prime-target pairs")
        for k, u in S.items():
            U = {l: None if u is None else u[l] for l in range(nl)}; q, w = meas("swap", U), meas("same", U); sw, sa = g(((q[0] - c[0]) + (c[1] - q[1])) / 2), b - g(w[1] - w[0]); units[f, k] = (sw, sa); x, y = ci(sw), ci(sa); rows.append((f, k, *x, *y, m)); print(f"  {k:18} other structure {x[0]:4.0f} [{x[1]:.0f}, {x[2]:.0f}]   same structure {y[0]:4.0f} [{y[1]:.0f}, {y[2]:.0f}]", flush=True)
    torch.save(units, CODE / "results/equal_prime.pt"); csv.writer(open(CODE / "results/equal_prime.csv", "w")).writerows([("pairs", "subspace", "other structure", "lo", "hi", "same structure", "lo", "hi", "items"), *rows])


if __name__ == "__main__": main()
