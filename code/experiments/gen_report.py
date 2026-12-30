"""Tables for swap_generate.py, from the labels of label_prep.py.   python code/experiments/gen_report.py [results/sec44/gen]

1 the labeller against the sentences with a known answer
2 how often GPT-2 writes each structure, per condition; the priming effect in what it writes, and the donor effect of the swap (95% intervals: bootstrap over prime pairs)
3 grammatical sentences per condition
4 variety: how many different verbs (ACT/PAS) or things and receivers (DO/PO) among the sentences with the structure, and how often a content word of the
  prime or of the donor is written
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prime_positions import ROOT, content, stem      # noqa: E402
FORMS = {"AP": ("active", "passive"), "DP": ("DO", "PO")}; NAMES = {"AP": "ACT/PAS", "DP": "DO/PO"}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sec44/gen"; rows = [json.loads(l) for l in open(folder / "generated.jsonl")]; key = json.load(open(folder / "label/key.json")); lab = {}
    for p in sorted((folder / "label").glob("chunk_*.labels.jsonl")):
        for l in open(p):
            l = l.strip()
            if l.startswith("{"):
                try: d = json.loads(l); lab[d["id"]] = d
                except Exception: pass
    by_sent = {(v["family"], v["sentence"]): lab.get(k) for k, v in key.items()}; miss = [k for k in key if k not in lab]; print(f"{len(lab)} labels for {len(key)} sentences; {len(miss)} missing")
    for f in FORMS:
        g = [(v["gold"], lab[k]["structure"]) for k, v in key.items() if v["family"] == f and v["gold"] and k in lab]
        if g: print(f"labeller check, {NAMES[f]}: {sum(a == b for a, b in g)} of {len(g)} known sentences right; errors: {dict(Counter((a, b) for a, b in g if a != b))}")
    rng = random.Random(0)
    for f, (s0, s1) in FORMS.items():
        R = [dict(r, lab=by_sent.get((f, r["sentence"]))) for r in rows if r["family"] == f]; R = [r for r in R if r["lab"]]; pairs = sorted({r["pair"] for r in R})
        if not R: continue
        cell = defaultdict(list); [cell[r["cond"], r["k"]].append(r) for r in R]
        def rate(sel, fn, boot=None):
            """share of the rows of a selection for which fn holds; boot: a resampled list of pairs"""
            if boot is None: return sum(map(fn, sel)) / max(1, len(sel))
            by = defaultdict(list); [by[r["pair"]].append(fn(r)) for r in sel]; v = [x for p in boot for x in by.get(p, [])]; return sum(v) / max(1, len(v))
        B = [[rng.choice(pairs) for _ in pairs] for _ in range(1000)]
        def ci(fn):
            v = sorted(fn(b) for b in B); return fn(None), v[25], v[975]
        is1 = lambda r: r["lab"]["structure"] == s1; is0 = lambda r: r["lab"]["structure"] == s0; okf = lambda r: bool(r["lab"].get("ok")); pct = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"
        print(f"\n\n================ {NAMES[f]}: {len(R)} written sentences, {len(pairs)} prime pairs; e.g. \"{R[5]['sentence']}\"")
        print(f"\n-- What GPT-2 writes, % of sentences [95% interval]\n   {'condition':44}{s1:>18}{s0:>18}{'grammatical':>18}{'n':>6}")
        names = [(("none", -1), "no prime"), (("prime", 0), f"real {s0} prime"), (("prime", 1), f"real {s1} prime")]
        for sub in ("trained", "random"): names += [((f"{sub}/same", 0), f"{s0} prime + {s0} donor, {sub}"), ((f"{sub}/other", 0), f"{s0} prime + {s1} donor, {sub}"), ((f"{sub}/other", 1), f"{s1} prime + {s0} donor, {sub}"), ((f"{sub}/same", 1), f"{s1} prime + {s1} donor, {sub}")]
        for c, n in names: print(f"   {n:44}{pct(ci(lambda b, c=c: rate(cell[c], is1, b))):>18}{pct(ci(lambda b, c=c: rate(cell[c], is0, b))):>18}{pct(ci(lambda b, c=c: rate(cell[c], okf, b))):>18}{len(cell[c]):>6}")
        def choice(sel, b):
            """share of form 1 among the sentences with form 0 or 1: the choice between the two structures"""
            a, z = rate(sel, is1, b), rate(sel, is0, b); return a / max(1e-9, a + z)
        for label, fn in ((f"share of {s1} among all sentences", lambda sel, b: rate(sel, is1, b)), (f"share of {s1} among {s0} + {s1} sentences", choice)):
            prim = lambda b: fn(cell["prime", 1], b) - fn(cell["prime", 0], b); print(f"\n-- Priming and donor effect, measured as: {label}")
            print(f"   priming by a real prime: {pct(ci(prim))} points")
            for sub in ("trained", "random"):
                don = lambda b: ((fn(cell[f"{sub}/other", 0], b) - fn(cell[f"{sub}/same", 0], b)) + (fn(cell[f"{sub}/same", 1], b) - fn(cell[f"{sub}/other", 1], b))) / 2
                print(f"   donor effect, {sub:8} {pct(ci(don))} points  = {pct(ci(lambda b: don(b) / max(1e-9, prim(b)) if prim(b) > 0 else float('nan')))} % of priming")
        print(f"\n-- Variety among the sentences that have the structure (first number: sentences; then different {'verbs' if f == 'AP' else 'things, receivers'}; then the most frequent)")
        word = (lambda r: (r["lab"].get("verb") or "").lower()) if f == "AP" else (lambda r: (r["lab"].get("thing") or "").lower())
        groups = [(f"real {s1} prime", cell["prime", 1], is1), (f"{s0} prime + {s1} donor, trained", cell["trained/other", 0], is1), (f"{s0} prime + {s1} donor, random", cell["random/other", 0], is1), (f"real {s0} prime", cell["prime", 0], is0),
                  (f"{s1} prime + {s0} donor, trained", cell["trained/other", 1], is0), (f"{s1} prime + {s0} donor, random", cell["random/other", 1], is0), ("no prime, " + s1, cell["none", -1], is1), ("no prime, " + s0, cell["none", -1], is0)]
        for n, sel, fn in groups:
            H = [r for r in sel if fn(r)]; w = Counter(word(r) for r in H if word(r)); m = min(len(H), 30); sub = [len({word(r) for r in rng.sample(H, m)}) for _ in range(200)] if m else [0]
            extra = "" if f == "AP" else f"; {len({(r['lab'].get('receiver') or '').lower() for r in H})} receivers"
            print(f"   {n:40}{len(H):5} sentences, {len(w):4} different{extra}; in a random 30: {sum(sub) / len(sub):4.1f} different; top: " + ", ".join(f"{k} {v}" for k, v in w.most_common(5)))
        print("\n-- Copied words: % of written sentences that contain a content word of the prime / of the donor (after the given start)")
        def has(r, src):
            if not r[src]: return False
            c = {stem(w) for w in content(r[src])} - {stem(w) for w in content(r["start"])} - {"very", "small", "big", "young"}; return bool(c & {stem(w) for w in re.findall(r"[a-z]+", r["sentence"][len(r["start"]):].lower())})
        for c, n in names[1:]: print(f"   {n:44} prime {100 * rate(cell[c], lambda r: has(r, 'prime')):5.1f}   donor {100 * rate(cell[c], lambda r: has(r, 'donor')):5.1f}")


if __name__ == "__main__": main()
