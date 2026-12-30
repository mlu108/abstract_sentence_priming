"""Section 4.4, both sides at once: WHICH TOKEN OF THE PRIME moves WHICH WORD OF THE NEXT SENTENCE?   (classic primes, no training)

    python code/experiments/prime_by_target.py [--cap 150]        # -> results/sec44/prime_by_target.pt, and a table per construction

One token of the prime gets the donor's values inside the subspace (the other tokens are free to change), and the change of log P is read at every word of
the next sentence, as in Section 4.4:  moved(word) = mean of (a) prime of the other structure + donor of the same structure: rise, (b) the reverse: fall.
If each structure word of the prime only moves "its own" word of the next sentence (is -> is, by -> by), the table is diagonal: word classes are repeated one
by one. If one token of the prime moves several later words, it carries more than its own word class.
"""
import argparse, sys
from collections import Counter
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prime_positions import HOOK, ROOT, Model, kinds_of, pairs_of, pick_device, plan, stimuli, text     # noqa: E402
from probe import load_probe                                                                             # noqa: E402
NAMES = {"AP": "ACT/PAS", "DP": "DO/PO", "GEN": "'s/of"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=""); ap.add_argument("--cap", type=int, default=0); ap.add_argument("--families", default="AP,DP,GEN"); ap.add_argument("--random", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--out", default="results/sec44/prime_by_target.pt"); a = ap.parse_args(); dev = pick_device(a.device); torch.set_grad_enabled(False); G = Model(dev); X = stimuli(None)
    S = {"trained": load_probe("joint").to(dev)} | {f"random {g}": torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0].to(dev) for g in range(21, 21 + a.random)} | {"whole": None}; out = {}
    split = lambda s: [G.ids(w if w == "'s" else " " + w) for w in s.rstrip(".").replace("'s", " 's").split()] + [G.ids(".")]
    for f in a.families.split(","):
        f0, f1, Q = X[f][:3]; J = pairs_of(G, f, X, 6); J = [J[round(i * (len(J) - 1) / (a.cap - 1))] for i in range(a.cap)] if a.cap and a.cap < len(J) else J
        W = [[split(text(y[t])) for t in (f0, f1)] for *_, y in J]; L = [[[G.labels(f, k, e["t"][k]) for k in (0, 1)] for e in (x, z)] for _, x, z, _ in J]; nw = [len(W[0][t]) for t in (0, 1)]; nmin = min(x["n"] for _, x, _, _ in J)
        rows = [(n_, k, t) for n_ in range(len(J)) for k in (0, 1) for t in (0, 1)]

        def run(d, subs):
            """{subspace: [prime form, next sentence, pair, word] log P}; d: the token d before the last one is swapped, "all": every token, None: no swap"""
            R = {s: torch.zeros(2, 2, len(J), max(nw)) for s in subs}
            for b in range(0, len(rows), a.batch):
                I = rows[b:b + a.batch]; x, tm, V, _ = G.batch([(J[n_][1]["t"][k], None if d is None else J[n_][2]["t"][1 - k], sum(W[n_][t], [])) for n_, k, t in I]); M = torch.zeros(len(I), x.shape[1], 1, device=dev)
                for i, (n_, k, t) in enumerate(I):
                    n = J[n_][1]["n"]
                    if d is not None: M[i, 1:n, 0] = 1 if d == "all" else plan(f"one:{n - 1 - d}", n, None, 0)[0][1:].to(dev)
                for s in subs:
                    hooks = []
                    if d is not None:
                        def hook_for(l, u=S[s]):
                            def fn(h, hook): e = V[:, l] - h; return h + M * (e if u is None else e @ u[l] @ u[l].T)
                            return fn
                        hooks = [(HOOK(l), hook_for(l)) for l in range(12)]
                    h = G.m.run_with_hooks(x, return_type=None, stop_at_layer=12, fwd_hooks=hooks); lp = torch.log_softmax(G.m.unembed(G.m.ln_final(h[:, :-1])).float(), -1).gather(-1, x[:, 1:, None])[..., 0].cpu()
                    for i, (n_, k, t) in enumerate(I):
                        p = J[n_][1]["n"] - 1
                        for j, w in enumerate(W[n_][t]): R[s][k, t, n_, j] = lp[i, p:p + len(w)].sum(); p += len(w)
            return R

        c = run(None, ["-"])["-"]; it = torch.tensor([j[0] for j in J]); g = lambda v: torch.stack([v[it == i].mean(0) for i in it.unique()])          # per target item
        clean = [g(c[t, t] - c[1 - t, t])[:, :nw[t]] for t in (0, 1)]; res = {"clean": clean}; words = [[w for w in text(Q[0][t]).rstrip(".").replace("'s", " 's").split()] + ["."] for t in (f0, f1)]
        for d in ["all"] + list(range(nmin - 2, -1, -1)):
            for s, r in run(d, list(S)).items(): res[s, d] = [g((r[1 - t, t] - c[1 - t, t] + c[t, t] - r[t, t]) / 2)[:, :nw[t]] for t in (0, 1)]
        lab = lambda d: "/".join(Counter(l[0][k][len(l[0][k]) - 1 - d] for l in L).most_common(1)[0][0] for k in (0, 1))
        out[f] = dict(res=res, words=words, labels={d: lab(d) for d in range(nmin - 1)}, pairs=len(J), forms=(f0, f1)); torch.save(out, ROOT / a.out)
        print(f"\n================ {NAMES[f]}: {len(J)} prime-target pairs, {len(clean[0])} target items. Change of log P (nats x 100) at each word of the next sentence")
        for t in (0, 1):
            print(f"\n   next sentence {(f0, f1)[t]}:" + " " * 22 + "".join(f"{w[:9]:>10}" for w in words[t]))
            print(f"   {'real priming':36}" + "".join(f"{100 * v:10.0f}" for v in clean[t].mean(0)))
            for name, key in (("trained subspace", ["trained"]), ("random subspaces", [s for s in S if s.startswith("random")]), ("whole representation", ["whole"])):
                print(f"   {name}")
                for d in ["all"] + list(range(nmin - 2, -1, -1)):
                    v = sum(res[s, d][t].mean(0) for s in key) / len(key); print(f"     {'every token' if d == 'all' else 'only ' + lab(d):34}" + "".join(f"{100 * x:10.0f}" for x in v))
    print(f"\nsaved {ROOT / a.out}")


if __name__ == "__main__": main()
