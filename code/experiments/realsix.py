# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Real sentences of six structures (UD English EWT), in matched pairs: ACT / PAS, DO / PO, 's / of. Texts only; used by realall.py.
Sources never used to train the subspaces: train documents of fold 0 (the subspaces are trained on fold 1), and the dev and test parts.  python realsix.py  prints counts."""
import random, re
from collections import Counter
from natural import DAT, corpus, fold_of
from seq_items import ROOT
PAIRS = {"AP": ("ACT", "PAS"), "DP": ("DO", "PO"), "GEN": ("POS", "OF")}


def sentences(part):
    doc = text = None; rows = []
    for line in open(ROOT / f"external_data/ud_english_ewt/en_ewt-ud-{part}.conllu", encoding="utf-8"):
        if line.startswith("# newdoc"): doc = line.split("=")[-1].strip()
        elif line.startswith("# text ="): text = line.split("=", 1)[1].strip()
        elif line[0].isdigit(): f = line.rstrip("\n").split("\t"); rows += [f] if f[0].isdigit() else []
        elif not line.strip() and rows: yield doc, text, rows; rows = []


def labels(rows):
    """which of the six structures the sentence has"""
    kids = {}; [kids.setdefault(r[6], []).append(r) for r in rows]; k = lambda r: kids.get(r[0], []); case = lambda r, w: any(c[7] == "case" and c[2].lower() == w for c in k(r)); t = set()
    for r in rows:
        rel = {c[7] for c in k(r)}
        if r[3] == "VERB":
            if "aux:pass" in rel: t.add("PAS")
            elif "obj" in rel and "nsubj" in rel and "iobj" not in rel: t.add("ACT")
            if "iobj" in rel and "obj" in rel: t.add("DO")
            if "obj" in rel and r[2].lower() in DAT and any(c[7].startswith("obl") and case(c, "to") for c in k(r)): t.add("PO")
        if r[7] == "nmod:poss" and any(c[7] == "case" for c in k(r)): t.add("POS")
        if r[7] == "nmod" and r[3] in ("NOUN", "PROPN") and case(r, "of"):
            h = next((x for x in rows if x[0] == r[6]), None)                                                                 # "the hat of the nun": definite head, not "a lot of", "one of"
            t.add("OF" if h and h[3] == "NOUN" and any(c[7] == "det" and c[2].lower() == "the" for c in k(h)) and h[2].lower() not in ("rest", "number", "kind", "sort", "type", "end", "lot", "part", "most", "majority", "bottom", "top", "middle") else "of (other)")
    return t


def usable(text): return 5 <= len(text.split()) <= 25 and re.fullmatch(r"[A-Za-z0-9 ,.'!?;:\"$%()-]+", text) and text[0].isupper() and text[-1] in ".!" and "www" not in text and "http" not in text


def more():
    """the same labels for other UD English treebanks (never used in training): GUM, LinES, ParTUT, PUD, GENTLE"""
    for f in sorted((ROOT / "external_data/ud_english_more").glob("*.conllu")):
        text = None; rows = []
        for line in open(f, encoding="utf-8"):
            if line.startswith("# text ="): text = line.split("=", 1)[1].strip()
            elif line[0].isdigit(): x = line.rstrip("\n").split("\t"); rows += [x] if x[0].isdigit() else []
            elif not line.strip() and rows: yield f.name, text, rows; rows = []


def matched(seed=0, cap=250, extra=False):
    """{alternation: [(text of form 0, text of form 1, neutral text)]}: same length (+-3 words); neither has the other form; neutral = none of the six"""
    fo = fold_of(corpus()); S = [(t, labels(r)) for p in ("train", "dev", "test") for doc, t, r in sentences(p) if usable(t) and (p != "train" or fo[doc] == 0)]
    if extra: old = {t for p in ("train", "dev", "test") for _, t, _ in sentences(p)}; S += [(t, labels(r)) for _, t, r in more() if usable(t) and t not in old and "to date" not in t]
    S = list({t: (t, l) for t, l in S}.values()); rng = random.Random(seed); rng.shuffle(S); out = {}; neutral = [t for t, l in S if not l]
    for a, (f0, f1) in PAIRS.items():
        A, B = [t for t, l in S if f0 in l and f1 not in l and not (a == "GEN" and "of (other)" in l) and not (a == "AP" and l & {"DO", "PO"})], [t for t, l in S if f1 in l and f0 not in l]; small, big = (A, B) if len(A) <= len(B) else (B, A); used, res = set(), []
        for x in small:
            c = [y for y in big if y not in used and abs(len(y.split()) - len(x.split())) <= 3]; n = [y for y in neutral if y not in used and abs(len(y.split()) - len(x.split())) <= 3]
            if c and n: c = min(c, key=lambda y: abs(len(y.split()) - len(x.split()))); used |= {c, n[0]}; res.append((x, c, n[0]) if small is A else (c, x, n[0]))
        out[a] = res[:cap]
    return out, Counter(l for _, t in S for l in t), len(S)


if __name__ == "__main__":
    M, c, n = matched(); print(n, "usable unseen sentences", dict(c))
    for a, v in M.items():
        print(a, len(v), "pairs; mean words", [round(sum(len(x[i].split()) for x in v) / len(v), 1) for i in range(3)])
        for x in v[:4]: print("    ", " | ".join(x))
