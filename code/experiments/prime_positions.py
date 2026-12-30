"""Section 4.4, prime side: at WHICH TOKENS OF THE PRIME does the subspace carry the structure, and is that tied to the token's position?
No training. Classic primes with equal token length (the same items, donors and measure as prime_eq.py / Section 4.1), so "all" reproduces the report.

    python code/experiments/prime_positions.py --full --random 20 --seeds 42,43,44    # everything, all pairs of the report (GPU)  -> results/sec44/prime_positions.pt
    python code/experiments/prime_positions.py --cap 150                              # a first look on a laptop: 150 pairs per construction, fewer controls per token
    python code/experiments/prime_positions.py --smoke                                # 40 pairs per construction
    python code/experiments/positions_report.py                      # tables from the saved file

The report swaps the subspace at EVERY token of the prime (but the first). Here only a part of the prime is swapped, or the donor's tokens are moved:

  all            every token (the report)
  one:p          only token p (counted from the start; the analysis also counts from the end)
  drop:p         every token but p (only with --full)
  prefix:p       tokens 1..p            suffix:p   tokens p..last
  only_marker    only where the prime or the donor has a marker of the structure (is, by | to | 's, of)
  only_verb      only at the verb / participle        only_rest   nouns, determiners, adjectives        only_period   the final period
  drop_marker    everything but the markers           no_marker_verb   everything but markers and verb (= rest + period)
  shuffle        every token, but the donor's tokens come in a random order (the period stays last): does the ORDER of the donor's tokens matter?
  mean           every token gets the donor's average over its tokens: is one sentence-level value enough?
  shift+1, shift-1   token t gets the donor's token t+1 / t-1

Each one for the trained subspace, random subspaces and the whole representation, with a donor of the OTHER structure ("swap": priming should move) and of
the SAME structure ("same": nothing should change). Saved: log P of both next sentences after both primes, per prime-target pair; all measures are derived
from that in positions_report.py.
"""
import argparse, os, random, sys, time
from pathlib import Path
import torch
os.environ.setdefault("H3_END", "2")
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code/experiments")]
from probe import HOOK, load_model, load_probe                                 # noqa: E402
from prime_eq import ADJ, forms                                                 # noqa: E402
from sentence_priming import content, stem, stimuli, text                      # noqa: E402

CLOSED = {"the", "a", "an", "is", "by", "to", "of", "'s", "very"}
ROLES = {("AP", 0): ["agent", "verb", "patient"], ("AP", 1): ["patient", "participle", "agent"], ("DP", 0): ["subject", "verb", "recipient", "theme"],
         ("DP", 1): ["subject", "verb", "theme", "recipient"], ("GEN", 0): ["owner", "thing", "pred"], ("GEN", 1): ["thing", "owner", "pred"]}
MARK = {"AP": {"is", "by"}, "DP": {"to"}, "GEN": {"'s", "of"}}
VERB = {"verb", "participle"}


def pick_device(name):
    if name: return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Model:
    def __init__(self, dev): self.m = load_model(dev); self.dev = dev; self.memo = {}

    def ids(self, t): return self.m.tokenizer(t, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def acts(self, s):
        """[12, tokens, 768]: residual stream before every layer, unpatched"""
        if s not in self.memo:
            z = {}; self.m.run_with_hooks(torch.tensor([self.ids(s)], device=self.dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(12)])
            self.memo[s] = torch.stack([z[l] for l in range(12)])
        return self.memo[s]

    def labels(self, f, k, s):
        """one label per token of prime s (form k of construction f): the word itself for function words, its role for content words"""
        words = s.rstrip(".").replace("'s", " 's").split(); roles = iter(ROLES[f, k]); out, q = [], []
        for i, w in enumerate(words):
            t = self.ids(w if i == 0 or w == "'s" else " " + w); lw = w.lower()
            lab = lw if lw in CLOSED else "adj" if lw in ADJ[f] else next(roles, "word")
            out += [lab] * len(t); q += t
        q += self.ids("."); out.append("."); assert q == self.ids(s), s
        return out

    @torch.no_grad()
    def batch(self, jobs):
        """jobs: [(prime text, donor text or None, target ids)] -> tokens x [B, T], target mask, the donor's values at the same token [B, 12, T, 768], its mean over tokens [B, 12, 1, 768]"""
        P = [self.ids(p) for p, *_ in jobs]; T = max(len(p) + len(j[2]) for p, j in zip(P, jobs)); B = len(jobs)
        x = torch.zeros(B, T, dtype=torch.long, device=self.dev); tm = torch.zeros(B, T - 1, device=self.dev); V = torch.zeros(B, 12, T, 768, device=self.dev); mu = torch.zeros(B, 12, 1, 768, device=self.dev)
        for i, (p, j) in enumerate(zip(P, jobs)):
            x[i, :len(p) + len(j[2])] = torch.tensor(p + j[2], device=self.dev); tm[i, len(p) - 1:len(p) + len(j[2]) - 1] = 1
            if j[1] is not None: A = self.acts(j[1]); V[i, :, :len(p)] = A; mu[i] = A[:, 1:].mean(1, keepdim=True)
        return x, tm, V, mu

    @torch.no_grad()
    def logp(self, x, tm, V=None, M=None, U=None):
        """log P(target | prime) per row; V [B, 12, T, 768] values to set, M [B, T, 1] where; U: [12, 768, r] or None = whole representation"""
        hooks = []
        if V is not None:
            def hook_for(l):
                u = None if U is None else U[l]
                def fn(h, hook): e = V[:, l] - h; return h + M * (e if u is None else e @ u @ u.T)
                return fn
            hooks = [(HOOK(l), hook_for(l)) for l in range(12)]
        h = self.m.run_with_hooks(x, return_type=None, stop_at_layer=12, fwd_hooks=hooks); i, j = tm.nonzero(as_tuple=True)                 # the vocabulary is only needed at the words of the next sentence
        lp = torch.log_softmax(self.m.unembed(self.m.ln_final(h[i, j][:, None]))[:, 0].float(), -1).gather(-1, x[i, j + 1][:, None])[:, 0]
        return torch.zeros(len(x), device=self.dev).index_add_(0, i, lp).cpu()


def pairs_of(G, f, X, per):
    """the prime-target pairs of prime_eq.py: [(target item, prime entry, donor entry, target)]"""
    f0, f1, Q = X[f][:3]; n = lambda s: len(G.ids(s)); E = []; rng = random.Random(0); J = []
    for i, x in enumerate(Q):
        for more in (0, 1):
            S, l = forms(f, x, more); s = next((s for s in S if n(s) == n(l)), None)
            if s: E.append(dict(i=i, more=more, t=(s, l), n=n(l), c={stem(w) for w in content(*x[f0], *x[f1])}))
    for i, y in enumerate(Q):
        cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [e for e in E if not e["c"] & cy]
        for x in rng.sample(ok, min(per, len(ok))):
            z = [e for e in E if e["i"] != x["i"] and e["n"] == x["n"] and e["more"] == x["more"]]
            if z: J.append((i, x, rng.choice(z), y))
    return J


def kinds_of(f, a, b):
    """part of the prime that each token position belongs to, from the labels of the prime (a) and of the donor (b)"""
    out = []
    for p, (x, y) in enumerate(zip(a, b)):
        out.append("first" if p == 0 else "period" if p == len(a) - 1 else "marker" if {x, y} & MARK[f] else "verb" if {x, y} & VERB else "rest")
    return out


CORE = ["all", "only_marker", "only_verb", "only_rest", "only_period", "drop_marker", "no_marker_verb", "shuffle", "mean", "shift+1", "shift-1"]


def by_token(nmax, loo):
    """one condition per token position"""
    return [f"{c}:{p}" for c in ("one", "drop")[:1 + loo] for p in range(1, nmax)] + [f"prefix:{p}" for p in range(1, nmax - 1)] + [f"suffix:{p}" for p in range(2, nmax)]


def plan(cond, n, kinds, seed):
    """(mask over the n prime tokens, donor token for every prime token or "mean")"""
    m = torch.zeros(n); src = list(range(n)); last = n - 1; body = range(1, n)
    if ":" in cond:
        c, p = cond.split(":"); p = int(p)
        if p > last: return None, None                                         # this prime has no such token
        on = {"one": [p], "drop": [q for q in body if q != p], "prefix": [q for q in body if q <= p], "suffix": [q for q in body if q >= p]}[c]
    elif cond.startswith("only_"): on = [q for q in body if kinds[q] == cond[5:]]
    elif cond == "drop_marker": on = [q for q in body if kinds[q] != "marker"]
    elif cond == "no_marker_verb": on = [q for q in body if kinds[q] in ("rest", "period")]
    else:
        on = list(body)
        if cond == "shuffle": mid = list(range(1, last)); random.Random(seed).shuffle(mid); src = [0] + mid + [last]
        elif cond == "mean": src = "mean"
        elif cond == "shift+1": src = [0] + [min(q + 1, last) for q in body]
        elif cond == "shift-1": src = [0] + [max(q - 1, 1) for q in body]
        else: assert cond == "all", cond
    if not on: return None, None
    m[on] = 1; return m, src


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--per", type=int, default=6, help="primes per target item (6 = the report)")
    ap.add_argument("--random", type=int, default=3, help="number of random subspaces (draws 21, 22, ...)"); ap.add_argument("--seeds", default="42", help="training seeds of the joint probe, e.g. 42,43,44")
    ap.add_argument("--probe", default="joint"); ap.add_argument("--families", default="AP,DP,GEN"); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--out", default="results/sec44/prime_positions.pt")
    ap.add_argument("--only", default="", help="comma list of conditions (default: all of them)"); ap.add_argument("--cap", type=int, default=0, help="at most this many prime-target pairs per construction, evenly spread over the target items (0 = all, as in the report)")
    ap.add_argument("--full", action="store_true", help="the conditions per token position (one, prefix, suffix) also with the same-structure donor and every random subspace, plus drop:p; default: other-structure donor, the trained subspaces, one random subspace and the whole representation"); ap.add_argument("--pos-random", action="store_true", help="the conditions per token position with every random subspace"); ap.add_argument("--pos-same", action="store_true", help="the conditions per token position also with the same-structure donor"); a = ap.parse_args()
    dev = pick_device(a.device); torch.set_grad_enabled(False); t0 = time.time(); G = Model(dev); X = stimuli(None)
    S = {f"trained s{s}": load_probe(a.probe, int(s)).to(dev) for s in a.seeds.split(",")}
    S |= {f"random {g}": torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0].to(dev) for g in range(21, 21 + a.random)} | {"whole": None}
    out = dict(args=vars(a), device=dev); path = ROOT / a.out; path.parent.mkdir(parents=True, exist_ok=True)
    for f in a.families.split(","):
        f0, f1, Q = X[f][:3]; J = pairs_of(G, f, X, a.per); cap = 40 if a.smoke else a.cap; J = [J[round(i * (len(J) - 1) / (cap - 1))] for i in range(cap)] if cap and cap < len(J) else J
        Y = [[G.ids(" " + text(y[t])) for t in (f0, f1)] for *_, y in J]; L = [[G.labels(f, k, e["t"][k]) for k in (0, 1)] for _, x, z, _ in J for e in (x, z)]; L = [(L[2 * i], L[2 * i + 1]) for i in range(len(J))]
        nmax = max(x["n"] for _, x, _, _ in J); keep = lambda c: [x for x in c if not a.only or x in a.only.split(",")]; C, CP = keep(CORE), keep(by_token(nmax, a.full)); few = [s for s in S if a.full or a.pos_random or s.startswith("trained") or s in ("random 21", "whole")]
        meta = dict(item=[j[0] for j in J], n=[j[1]["n"] for j in J], more=[j[1]["more"] for j in J], prime=[j[1]["t"] for j in J], donor=[j[2]["t"] for j in J], labels=[l[0] for l in L], donor_labels=[l[1] for l in L], target=[[text(y[t]) for t in (f0, f1)] for *_, y in J], forms=(f0, f1))

        def run(conds, kind, subs):
            """{(subspace, cond): [prime form, target form, pair] log P}; NaN where the prime has no such token. conds = None: no swap"""
            R = {(s, c): [] for s in subs for c in (conds or [None])}; rows = [(n_, k, t) for n_ in range(len(J)) for k in (0, 1) for t in (0, 1)]
            for b in range(0, len(rows), a.batch):
                I = rows[b:b + a.batch]; d = lambda k: 1 - k if kind == "swap" else k
                x, tm, V, mu = G.batch([(J[n_][1]["t"][k], None if conds is None else J[n_][2]["t"][d(k)], Y[n_][t]) for n_, k, t in I]); T = x.shape[1]
                for cond in (conds or [None]):
                    if cond is None:
                        r = G.logp(x, tm)
                        for s in subs: R[s, cond].append(r)
                        continue
                    M = torch.zeros(len(I), T, 1, device=dev); ix = torch.arange(T, device=dev).repeat(len(I), 1); bad = torch.zeros(len(I), dtype=torch.bool); mean = False
                    for i, (n_, k, t) in enumerate(I):
                        n = J[n_][1]["n"]; m, src = plan(cond, n, kinds_of(f, L[n_][0][k], L[n_][1][d(k)]), 1000 * n_ + k)
                        if m is None: bad[i] = True; continue
                        M[i, :n, 0] = m.to(dev)
                        if src == "mean": mean = True
                        else: ix[i, :n] = torch.tensor(src, device=dev)
                    W = mu.expand(-1, -1, T, -1) if mean else V if cond not in ("shuffle", "shift+1", "shift-1") else V.gather(2, ix[:, None, :, None].expand(-1, 12, -1, 768))
                    for s in subs: r = G.logp(x, tm, W, M, S[s]); r[bad] = float("nan"); R[s, cond].append(r)
            return {k: torch.cat(v).view(len(J), 2, 2).permute(1, 2, 0).clone() for k, v in R.items()}

        c = run(None, None, ["-"])["-", None]; pn = torch.sigmoid(c[:, 1] - c[:, 0]); base = pn[1] - pn[0]; res = {"clean": c}
        print(f"\n[{f}] {len(J)} prime-target pairs, {len(set(meta['item']))} target items, primes of {sorted(set(meta['n']))} tokens, {len(C) + len(CP)} conditions; priming {100 * float(base.mean()):+.1f} points   {time.time() - t0:.0f}s", flush=True)
        print("   e.g.", " | ".join(J[0][1]["t"]), "->", " | ".join(meta["target"][0]))
        for kind, conds, subs in [("swap", C, list(S)), ("same", C, list(S)), ("swap", CP, few)] + ([("same", CP, few)] if a.full or a.pos_same else []):
            if not conds: continue
            for (s, cond), r in run(conds, kind, subs).items(): res[s, kind, cond] = r
            print(f"   {kind}, {len(conds)} conditions x {len(subs)} subspaces done   {time.time() - t0:.0f}s", flush=True); torch.save({**out, f: dict(meta=meta, res=res, conditions=C + CP)}, path)
        for name in S:
            if "all" not in C: break
            q = torch.sigmoid(res[name, "swap", "all"][:, 1] - res[name, "swap", "all"][:, 0]); mv = ((q[0] - pn[0]) + (pn[1] - q[1])) / 2
            print(f"   {name:12} all tokens swapped: {100 * float(mv.mean()):5.1f} points moved = {100 * float(mv.mean() / base.mean()):4.0f}% of priming (mean over pairs)", flush=True)
        out[f] = dict(meta=meta, res=res, conditions=C + CP); torch.save(out, path)
    print(f"saved {path}   {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
