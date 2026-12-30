"""Sentences of ALL OpenWebText documents grouped by their POS structure (tagger only, no parser).   python harvest_pos.py owt.parquet CPUS DOCS   (spaCy environment; run_struct.sh)

key = POS sequence with every noun phrase collapsed to NP, finite verb forms to V, adverbs left out; be, have, modals, participles, -ing, to-verbs, by / to / of and 's stay apart, e.g.
  The bird is hurt by the rabbit.  ->  NP BE VBN by NP          The old man gave his son a book.  ->  NP V NP NP          Mary's dog barked.  ->  NP 's NP V
Kept: 5-13 words, structures with 60+ sentences, at most 1500 of each; no treebank sentence.   -> <folder of the parquet>/pos_pool.jsonl   {text, doc, key}
"""
import json, random, re, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from harvest_owt import CPU, DOCS, SRC, fine, gold
NP = {"DT", "PDT", "PRP$", "WP$", "CD", "JJ", "JJR", "JJS", "NN", "NNS", "NNP", "NNPS", "PRP", "EX"}; HEAD = {"NN", "NNS", "NNP", "NNPS", "PRP", "EX", "CD", "DT"}; START = {"DT", "PDT", "PRP$", "PRP", "EX"}


def key(d):
    out, run = [], []
    def close():
        if run: out.append("NP" if any(t in HEAD for t in run) else "ADJ"); run.clear()
    for w in d:
        t, l = w.tag_, w.lower_
        if t in NP:
            if t in START and any(x in HEAD - {"DT"} for x in run): close()
            run.append(t); continue
        if t in ("RB", "RBR", "RBS") and l not in ("not", "n't") or t in ("HYPH", "``", "''") or (t == "." and w.i >= len(d) - 2): continue
        close(); m = w.lemma_.lower() if w.lemma_ else l
        out.append("BE" if t[0] == "V" and l in BE else "HAVE" if t[0] == "V" and l in HAVE else "not" if t in ("RB",) else "'s" if t == "POS" else l if l in ("by", "to", "of") else {"VBD": "V", "VBZ": "V", "VBP": "V", "MD": "MODAL", "IN": "PREP", "RP": "RP", "WP": "WH", "WDT": "WH", "WRB": "WH"}.get(t, t))
    close(); return " ".join(out)
BE = {"is", "are", "was", "were", "am", "be", "been", "being", "'s", "'re", "'m"}; HAVE = {"has", "have", "had", "'ve", "having"}


def work(items):
    import spacy; nlp = spacy.load("en_core_web_sm", exclude=["ner", "parser", "lemmatizer"]); nlp.enable_pipe("senter"); out = []
    P = [(p, i) for i, x in items for p in re.split(r"\n+", x.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')) if 5 <= len(p.split()) <= 400]
    for d, i in nlp.pipe(P, as_tuples=True, batch_size=64):
        for s in d.sents:
            t = s.text.strip()
            if fine(t, 13) and "  " not in t: out.append((t, i, key([w for w in s.as_doc() if not w.is_space])))
    return out


if __name__ == "__main__":
    import pyarrow.parquet as pq; t0 = time.time(); _, old = gold(); X = list(enumerate(pq.read_table(SRC, columns=["text"]).slice(0, DOCS)["text"].to_pylist())); n = 8 * CPU
    with Pool(CPU) as p: R = [r for q in p.imap_unordered(work, [X[i::n] for i in range(n)]) for r in q]
    R.sort(); R = list({r[0]: r for r in R if r[0] not in old}.values()); random.Random(0).shuffle(R); c = Counter(r[2] for r in R); got = Counter(); K = []
    for r in R:
        if c[r[2]] >= 60 and got[r[2]] < 1500: got[r[2]] += 1; K.append(r)
    with open(Path(SRC).parent / "pos_pool.jsonl", "w") as f: f.writelines(json.dumps(dict(text=t, doc=i, key=k)) + "\n" for t, i, k in K)
    print(f"{len(X)} documents, {len(R)} sentences, {len(c)} structures; kept {len(got)} structures, {len(K)} sentences  {time.time() - t0:.0f}s")
    ex = {}; [ex.setdefault(r[2], r[0]) for r in K]
    for i, (k, v) in enumerate(c.most_common(len(got))):
        if i < 25 or i % 60 == 0: print(f"  {v:6} {k:40} {ex[k]}")
    for k in ("NP V NP", "NP BE VBN by NP", "NP BE VBN", "NP V NP NP", "NP V NP to NP", "NP V NP of NP", "NP V NP 's NP", "NP 's NP V NP"): print(f"  {k:20} {c[k]:6} {ex.get(k)}")
