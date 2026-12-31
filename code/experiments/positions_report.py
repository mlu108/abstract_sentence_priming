"""Tables for prime_positions.py (Section 4.4, prime side).   python code/experiments/positions_report.py [results/sec44/prime_positions.pt [more runs on the same pairs]]  -> text, and <file>.csv

Scores, all in % of the priming effect, from P_N of the next sentence as in Section 4.1 (one value per target item, bootstrap over items for the 95% interval):
  donor effect   the prime is the same, the donor has the OTHER or the SAME structure: how far does the choice of the next structure follow the DONOR's structure?
                 0 = the donor's structure makes no difference, 100 = it decides as much as a real prime. This is the score to read.
  moved          the score of the report: donor of the other structure against no swap. It cannot tell "the donor's structure came in" from "the prime's own
                 structure was wiped out": if a swap only wipes out the prime's structure, both primes end in the middle and "moved" is 50%.
  same           donor of the SAME structure against no swap: % by which priming changes (0 = clean; negative = the swap wipes out structure).
  donor effect = moved + same / 2.
"""
import csv, sys
from collections import Counter
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]; NAMES = {"AP": "ACT/PAS", "DP": "DO/PO", "GEN": "'s/of"}


def pn(r): return torch.sigmoid(r[:, 1] - r[:, 0])                       # [prime form, pair]: P(next sentence has form 1)


class Fam:
    def __init__(self, d):
        self.meta, self.res = d["meta"], d["res"]; self.c = pn(self.res["clean"]); self.base = self.c[1] - self.c[0]; self.n = torch.tensor(self.meta["n"])
        it = torch.tensor(self.meta["item"]); self.ids = it.unique(); self.G = torch.stack([(it == i).float() for i in self.ids]); self.G /= self.G.sum(1, keepdim=True)        # pairs -> target items
        self.B = torch.randint(len(self.ids), (2000, len(self.ids)), generator=torch.Generator().manual_seed(0))
        self.subs = sorted({k[0] for k in self.res if k != "clean"}, key=lambda s: (not s.startswith("trained"), s.startswith("whole"), s))

    def moved(self, r, side=None):
        """per pair: priming moved by a swap. side 0: prime of form 0 gets form 1's values; side 1: the reverse; None: mean of both"""
        q = pn(r); a, b = q[0] - self.c[0], self.c[1] - q[1]; return a if side == 0 else b if side == 1 else (a + b) / 2

    def pct(self, v, ci=True):
        """per-pair values -> % of priming (items first), with a bootstrap interval; pairs with NaN (no such token) are left out"""
        ok = ~v.isnan(); w = self.G * ok; has = w.sum(1) > 0; w = w[has] / w[has].sum(1, keepdim=True); x = w @ v.nan_to_num(); b = (self.G @ self.base)[has]
        if not len(x): return (float("nan"),) * 3 if ci else float("nan")
        e = 100 * float(x.mean() / b.mean())
        if not ci: return e
        B = torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.quantile(100 * x[B].mean(1) / b[B].mean(1), torch.tensor([.025, .975])); return e, float(q[0]), float(q[1])

    def get(self, sub, kind, cond): return self.res.get((sub, kind, cond))

    def donor(self, swap, same):
        """per pair: effect of the donor's structure on the choice, the prime held fixed; a prime without the token keeps its clean value"""
        a, b = pn(swap), pn(same); none = a.isnan().all(0) & b.isnan().all(0); a, b = torch.where(a.isnan(), self.c, a), torch.where(b.isnan(), self.c, b); v = ((a[0] - b[0]) + (b[1] - a[1])) / 2; v[none] = float("nan"); return v

    def from_end(self, sub, kind, c, d):
        """the condition c at the token d before the last one (0 = the period), per pair"""
        out = torch.full((2, 2, len(self.n)), float("nan"))
        for n in self.n.unique().tolist():
            r = self.get(sub, kind, f"{c}:{n - 1 - d}")
            if r is not None and n - 1 - d >= 1: out[:, :, self.n == n] = r[:, :, self.n == n]
        return out

    def label(self, d=None, p=None):
        """most frequent words at a token position: form 0 / form 1 of the prime"""
        out = []
        for k in (0, 1):
            c = Counter(l[k][len(l[k]) - 1 - d if p is None else p] for l in self.meta["labels"] if (d if p is None else p) < len(l[k]) - (p is None)); out.append(c.most_common(1)[0][0] if c else "-")
        return "/".join(out)


def load(paths):
    """one result file, or several runs on the same pairs (their results are merged)"""
    D = torch.load(paths[0], map_location="cpu", weights_only=False)
    for q in paths[1:]:
        for f, d in torch.load(q, map_location="cpu", weights_only=False).items():
            if f in NAMES and f in D: assert d["meta"]["prime"] == D[f]["meta"]["prime"] and d["meta"]["target"] == D[f]["meta"]["target"], f"{q}: other pairs"; D[f]["res"].update(d["res"])
    return D


def main():
    paths = [Path(q) for q in sys.argv[1:]] or [ROOT / "results/sec44/prime_positions.pt"]; path = paths[0]; D = load(paths); rows = []; f3 = lambda t: f"{t[0]:4.0f} [{t[1]:.0f}, {t[2]:.0f}]"
    def add(f, table, cond, sub, e): rows.append(dict(construction=NAMES[f], table=table, condition=cond, subspace=sub, percent=round(e[0], 1), lo=round(e[1], 1), hi=round(e[2], 1)))
    for f in [k for k in D if k in NAMES]:
        F = Fam(D[f]); rnd = [s for s in F.subs if s.startswith("random")]; tr = [s for s in F.subs if s.startswith("trained")]
        print(f"\n\n================ {NAMES[f]}: {len(F.n)} prime-target pairs, {len(F.ids)} target items; priming {100 * float((F.G @ F.base).mean()):.1f} points")
        print("   e.g. prime", " | ".join(F.meta["prime"][0]), "   next sentence", " | ".join(F.meta["target"][0]))
        core = [c for c in ("all", "only_marker", "only_verb", "only_rest", "only_period", "drop_marker", "no_marker_verb", "shuffle", "mean", "shift+1", "shift-1") if F.get(F.subs[0], "swap", c) is not None]
        if F.get(F.subs[0], "same", "all") is not None:
            print("\n-- DONOR EFFECT when a part of the prime is swapped, or the donor's tokens are moved: % of priming [95% interval]")
            print(f"   {'':16}" + "".join(f"{s:>20}" for s in F.subs))
            for c in core:
                line = f"   {c:16}"
                for s in F.subs: e = F.pct(F.donor(F.get(s, "swap", c), F.get(s, "same", c))); add(f, "donor effect, part", c, s, e); line += f"{f3(e):>20}"
                print(line)
        print("\n-- The report's score for the same swaps: % of priming MOVED [95% interval]")
        print(f"   {'':16}" + "".join(f"{s:>20}" for s in F.subs))
        for c in core:
            line = f"   {c:16}"
            for s in F.subs: e = F.pct(F.moved(F.get(s, "swap", c))); add(f, "part", c, s, e); line += f"{f3(e):>20}"
            print(line)
        print("   by direction, trained subspace (first number: prime of form 0 gets form 1's values; second: the reverse)")
        for c in core: print(f"   {c:16}" + "".join(f"{F.pct(F.moved(F.get(s, 'swap', c), 0), False):9.0f} /{F.pct(F.moved(F.get(s, 'swap', c), 1), False):4.0f}" for s in tr))
        if F.get(F.subs[0], "same", "all") is not None:
            print("\n-- Control, donor of the SAME structure: % by which priming changes (0 = clean)")
            print(f"   {'':16}" + "".join(f"{s:>20}" for s in F.subs))
            for c in core:                                                    # a prime without such a token: nothing is swapped, so it keeps its clean value
                line = f"   {c:16}"
                for s in F.subs: q = pn(F.get(s, "same", c)); q = torch.where(q.isnan(), F.c, q); e = F.pct((q[1] - q[0]) - F.base); add(f, "same-structure control", c, s, e); line += f"{f3(e):>20}"
                print(line)
        few = [s for s in F.subs if any(k[0] == s and k[2].startswith("one:") for k in F.res if k != "clean")]
        if few:
            nmin, nmax = int(F.n.min()), int(F.n.max()); both = [s for s in few if any(k[0] == s and k[1] == "same" and k[2].startswith("one:") for k in F.res if k != "clean")]
            if both:
                print("\n-- DONOR EFFECT when only ONE token of the prime is swapped, counted from the end (0 = the period): % of priming")
                print(f"   {'from end':9}{'prime has (form 0/1)':24}" + "".join(f"{s:>20}" for s in both)); tot = {s: 0. for s in both}
                for d in range(nmin - 1):
                    line = f"   {d:<9}{F.label(d=d):24}"
                    for s in both: e = F.pct(F.donor(F.from_end(s, "swap", "one", d), F.from_end(s, "same", "one", d))); add(f, "donor effect, one token from end", str(d), s, e); tot[s] += e[0]; line += f"{f3(e):>20}"
                    print(line)
                print(f"   {'sum of the single tokens':33}" + "".join(f"{tot[s]:>13.0f}       " for s in both))
            print("\n-- Only ONE token of the prime swapped, counted from the end (0 = the period): % of priming moved")
            print(f"   {'from end':9}{'prime has (form 0/1)':24}" + "".join(f"{s:>20}" for s in few)); tot = {s: 0. for s in few}
            for d in range(nmin - 1):
                line = f"   {d:<9}{F.label(d=d):24}"
                for s in few: e = F.pct(F.moved(F.from_end(s, "swap", "one", d))); add(f, "one token, from end", str(d), s, e); tot[s] += e[0]; line += f"{f3(e):>20}"
                print(line)
            print(f"   {'sum of the single tokens':33}" + "".join(f"{tot[s]:>13.0f}       " for s in few))
            few = [s for s in few if any(k[0] == s and k[2].startswith("prefix:") for k in F.res if k != "clean")]
            print("\n-- The LAST tokens of the prime swapped (suffix), and the FIRST tokens (prefix): % of priming moved")
            print(f"   {'':33}" + "".join(f"{s:>20}" for s in few))
            for d in range(nmin - 1):
                line = f"   last {d + 1:<2} from {F.label(d=d):21}"
                for s in few: e = F.pct(F.moved(F.get(s, "swap", "all") if d == nmin - 2 and nmin == nmax else F.from_end(s, "swap", "suffix", d))); add(f, "last tokens", str(d + 1), s, e); line += f"{f3(e):>20}"
                print(line)
            for p in range(1, nmax - 1):
                line = f"   first {p:<2} up to {F.label(p=p):19}"
                for s in few: e = F.pct(F.moved(F.get(s, "swap", f"prefix:{p}"))); add(f, "first tokens", str(p), s, e); line += f"{f3(e):>20}"
                print(line)
    out = path.with_suffix(".csv"); w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); print(f"\nsaved {out}")


if __name__ == "__main__": main()
