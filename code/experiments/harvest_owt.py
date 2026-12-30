# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Natural sentences of the six structures from OpenWebText (the kind of text GPT-2 was trained on), found with a parser, with the sentence that follows each.

    sbatch run_harvest_owt.sh          -> data_owt/pairs.csv (doc, text, next, label, six), data_owt/check.txt      (needs spaCy; runs in its own environment, see the .sh)

label  the ONE of ACT PAS DO PO POS OF that the sentence has (a DO, PO, ... may also contain a plain transitive verb, as in structure_vectors.pool), "none" or "several".
six    every structure it has.      Same rules as realsix.labels, written for spaCy's dependency labels; check.txt compares them with the hand-made treebank labels.
Same text filters as natural.corpus: both sentences 5-20 words, plain characters, in the same paragraph. No sentence that occurs in a treebank is kept (those are the test sentences).
"""
import csv, random, re, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXT = HERE.parents[1] / "external_data"; SRC, CPU = sys.argv[1], int(sys.argv[2]); DOCS = int(sys.argv[3])
DAT = set("give show send hand sell offer throw lend bring tell teach pay write read grant assign recommend call feed pass mail award promise owe serve buy get make name bestow".split())      # natural.DAT
VAGUE = ("rest", "number", "kind", "sort", "type", "end", "lot", "part", "most", "majority", "bottom", "top", "middle"); SIX = ("ACT", "PAS", "DO", "PO", "POS", "OF")
OK = re.compile(r"[A-Za-z0-9 ,.'!?;:\"$%()-]+")
def fine(t, hi=20): return 5 <= len(t.split()) <= hi and OK.fullmatch(t) and t[0].isupper() and t[-1] in ".!?" and "www" not in t and "http" not in t


def labels(s):
    t = set()
    for w in s:
        K = list(w.children); D = {c.dep_ for c in K}
        if w.pos_ in ("VERB", "AUX"):
            do = "dobj" in D; io = any(c.dep_ == "dative" and c.pos_ != "ADP" for c in K)
            if "auxpass" in D: t.add("PAS")
            elif do and "nsubj" in D and not io: t.add("ACT")
            if do and io: t.add("DO")
            if do and w.lemma_ in DAT and any(c.dep_ in ("dative", "prep") and c.lower_ == "to" and any(g.dep_ == "pobj" for g in c.children) for c in K): t.add("PO")
        if w.dep_ == "poss" and any(c.dep_ == "case" for c in K): t.add("POS")
        if w.dep_ == "prep" and w.lower_ == "of" and w.head.pos_ in ("NOUN", "PROPN", "PRON", "NUM") and any(g.dep_ == "pobj" and g.pos_ in ("NOUN", "PROPN") for g in w.children):
            h = w.head; t.add("OF" if h.pos_ == "NOUN" and any(c.dep_ == "det" and c.lower_ == "the" for c in h.children) and h.lemma_ not in VAGUE else "of (other)")
    return t
def one(l): k = (l & set(SIX)) - {"ACT"} or l & set(SIX); return next(iter(k)) if len(k) == 1 and "of (other)" not in l else "none" if not l & set(SIX) else "several"


def work(job):
    import spacy; nlp = spacy.load("en_core_web_sm", disable=["ner"]); kind, items = job; out = []
    if kind == "check": return [one(labels(d)) for d in nlp.pipe(items, batch_size=128)]
    P = [(i, p) for i, x in items for p in re.split(r"\n+", x.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')) if 12 <= len(p.split()) <= 400]
    for d, i in nlp.pipe(((p, i) for i, p in P), as_tuples=True, batch_size=64):
        S = list(d.sents); T = [s.text.strip() for s in S]
        for a, b, s in zip(T, T[1:], S):
            if fine(a) and fine(b): l = labels(s); out.append((i, a, b, one(l), " ".join(x for x in SIX if x in l)))
    return out


def gold():
    """treebank sentences with the labels of realsix.labels (test material), and every treebank sentence"""
    sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]; import types                                  # realsix imports torch modules; only its two text functions are needed
    src = (HERE / "realsix.py").read_text(); m = types.ModuleType("r"); m.__dict__.update(re=re, random=random, Counter=Counter, DAT=DAT, ROOT=EXT.parent); exec(src[src.index("def sentences"):src.index("def usable")], m.__dict__); G = {}
    for p in ("train", "dev", "test"):
        for _, t, r in m.sentences(p): G[t] = m.labels(r)
    old = set(G); old |= {l.split("=", 1)[1].strip() for f in (EXT / "ud_english_more").glob("*.conllu") for l in open(f, encoding="utf-8") if l.startswith("# text =")}; return G, old


if __name__ == "__main__":
    import pyarrow.parquet as pq; t0 = time.time(); out = HERE / "data_owt"; out.mkdir(exist_ok=True); G, old = gold(); T = [t for t in G if fine(t, 25)]; random.Random(0).shuffle(T); T = T[:6000]
    X = pq.read_table(SRC, columns=["text"]).slice(0, DOCS)["text"].to_pylist(); X = list(enumerate(X)); n = 4 * CPU
    with Pool(CPU) as p: C = p.map(work, [("check", T[i::CPU]) for i in range(CPU)]); R = [r for q in p.imap_unordered(work, [("text", X[i::n]) for i in range(n)]) for r in q]
    pred = {t: l for i in range(CPU) for t, l in zip(T[i::CPU], C[i])}; L = [f"{len(T)} treebank sentences; a sentence counts for a structure if it is its only one"]
    for s in SIX: a, b = {t for t in T if one(G[t]) == s}, {t for t in T if pred[t] == s}; L.append(f"{s:4} hand-labelled {len(a):4}, found {len(b):4}, precision {100 * len(a & b) / max(1, len(b)):.0f}%, recall {100 * len(a & b) / max(1, len(a)):.0f}%")
    seen, K = set(old), []; R.sort()
    for r in R:
        if r[1] not in seen and r[2] not in old: seen.add(r[1]); K.append(r)
    L.append(f"{len(X)} documents, {len(K)} sentence pairs kept: {dict(Counter(r[3] for r in K))}; {time.time() - t0:.0f}s"); (out / "check.txt").write_text("\n".join(L) + "\n"); print("\n".join(L)); random.Random(0).shuffle(K)
    cap = Counter(); w = csv.writer(open(out / "pairs.csv", "w")); w.writerow(("doc", "text", "next", "label", "six", "natural"))
    for i, r in enumerate(K):                                                                                              # the first 20,000 at random (natural proportions), then only the six, up to 4,000 each
        cap[r[3]] += 1
        if i < 20000 or r[3] in SIX and cap[r[3]] <= 4000: w.writerow((*r, int(i < 20000)))
    for s in SIX: print(s, " | ".join(r[1] for r in [r for r in K if r[3] == s][:5]))
