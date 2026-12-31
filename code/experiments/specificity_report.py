"""Tables for specificity_generate.py, from the labels of `label_prep.py <folder> spec`.   python code/experiments/specificity_report.py [results/sec44/spec]

For every donor kind (row) and every structure that GPT-2 can write (column): % of the written sentences with that structure, after a real prime, after a swap
of the trained subspace and after a swap of a random subspace. Then the LIFT of a cell: its % minus the mean % of the same column over the other donor kinds.
A donor is specific if the largest lift of its row is at its own structure. 95% intervals: bootstrap over items.
"""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_prep import OWN, ROOT      # noqa: E402
COLS = {"be": ["active", "passive_by", "passive_short", "get_passive", "progressive", "perfect", "be_adjective", "be_place", "other"], "give": ["DO", "PO", "to_place", "for_person", "other_pp", "one_object", "other"]}
SHORT = {"passive_by": "pas+by", "passive_short": "pas", "get_passive": "get-pas", "progressive": "prog", "be_adjective": "be+adj", "be_place": "be+place", "to_place": "to+place", "for_person": "for+pers", "other_pp": "other PP", "one_object": "one obj"}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sec44/spec"; rows = [json.loads(l) for l in open(folder / "generated.jsonl")]; key = json.load(open(folder / "label/key.json")); lab = {}
    for p in sorted((folder / "label").glob("chunk_*.labels.jsonl")):
        for l in open(p):
            l = l.strip()
            if l.startswith("{"):
                try: d = json.loads(l); lab[d["id"]] = d
                except Exception: pass
    by = {(v["family"], v["sentence"]): lab.get(k) for k, v in key.items()}; print(f"{len(lab)} labels for {len(key)} sentences; {len([k for k in key if k not in lab])} missing")
    for f in COLS:
        g = [(v["gold"], lab[k]["structure"]) for k, v in key.items() if v["family"] == f and v["gold"] and k in lab]
        if g: print(f"labeller check, \"{f}\" family: {sum(a == b for a, b in g)} of {len(g)} known sentences right; errors: {dict(Counter((a, b) for a, b in g if a != b))}")
    rng = random.Random(0); out = {}
    for f, cols in COLS.items():
        R = [dict(r, lab=by.get((f, r["sentence"]))) for r in rows if r["family"] == f]; R = [r for r in R if r["lab"]]
        if not R: continue
        kinds = list(OWN[f]); items = sorted({r["item"] for r in R}); B = [[rng.choice(items) for _ in items] for _ in range(1000)]; cell = defaultdict(lambda: defaultdict(list))
        for r in R: cell[r["cond"], r["kind"]][r["item"]].append(r["lab"]["structure"])
        def rate(cond, kind, c, b=None):
            v = [x == c for i in (b or items) for x in cell[cond, kind].get(i, [])]; return 100 * sum(v) / max(1, len(v))
        def lift(cond, kind, c, b=None): return rate(cond, kind, c, b) - sum(rate(cond, k, c, b) for k in kinds if k != kind) / (len(kinds) - 1)
        head = f"   {'donor kind':16}" + "".join(f"{SHORT.get(c, c):>10}" for c in cols)
        print(f"\n\n================ \"{f}\" family: {len(R)} written sentences, {len(items)} items, {len(kinds)} donor kinds; no prime: " + ", ".join(f"{SHORT.get(c, c)} {rate('none', 'none', c):.0f}" for c in cols))
        for cond, name in (("prime", "REAL PRIME"), ("trained", "SWAP, TRAINED subspace"), ("random", "SWAP, RANDOM subspaces")):
            print(f"\n-- {name}: % of written sentences with each structure (* = the donor's own structure); ok = % grammatical\n{head}{'ok':>7}")
            for k in kinds:
                ok = [bool(r["lab"].get("ok")) for r in R if r["cond"] == cond and r["kind"] == k]
                print(f"   {k:16}" + "".join(f"{rate(cond, k, c):>9.0f}{'*' if c == OWN[f][k] else ' '}" for c in cols) + f"{100 * sum(ok) / max(1, len(ok)):>7.0f}")
            print(f"\n-- {name}: LIFT = % minus the mean of the other donor kinds, in points. Own structure [95% interval]; the structure with the largest lift in the row\n{head}")
            own_best = 0; L = {}
            for k in kinds:
                v = {c: lift(cond, k, c) for c in cols}; L[k] = v; o = OWN[f][k]; bs = sorted(lift(cond, k, o, b) for b in B); best = max(cols, key=lambda c: v[c]); rank = 1 + sum(v[c] > v[o] for c in cols); own_best += best == o
                print(f"   {k:16}" + "".join(f"{v[c]:>+9.0f}{'*' if c == o else ' '}" for c in cols) + f"   own {v[o]:+5.1f} [{bs[25]:+.0f}, {bs[975]:+.0f}], rank {rank} of {len(cols)}" + ("" if best == o else f"; largest: {SHORT.get(best, best)} {v[best]:+.0f}"))
            out[f, cond] = L; mean_own = sum(L[k][OWN[f][k]] for k in kinds) / len(kinds); bs = sorted(sum(lift(cond, k, OWN[f][k], b) for k in kinds) / len(kinds) for b in B[:300])
            print(f"   own structure has the largest lift for {own_best} of {len(kinds)} donor kinds; mean lift of the own structure {mean_own:+.1f} points [{bs[7]:+.1f}, {bs[292]:+.1f}]")
        for cond in ("trained", "random"):
            a = [out[f, cond][k][c] for k in kinds for c in cols]; b = [out[f, "prime"][k][c] for k in kinds for c in cols]; ma, mb = sum(a) / len(a), sum(b) / len(b)
            r = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5; print(f"\n   similarity of the whole lift table to the real primes' table, {cond}: r = {r:.2f}")


if __name__ == "__main__": main()
