"""Structure of the generated sentences (spaCy environment, CPU).  python classify_gen.py x x x   -> results/steer/generated.csv.   (the three arguments are only read by harvest_owt.py)
A first generated sentence HAS a structure if its POS sequence (harvest_pos.key) contains the pattern below; it may have several."""
import csv, json, os, re
from collections import defaultdict
from pathlib import Path
import sys
sys.argv = [sys.argv[0], "x", "1", "1"]
import spacy
from harvest_pos import key
PAT = {"active": r"^NP V NP", "passive": r"\bBE VBN\b", "DO": r"\b(V|VB) NP NP\b", "PO": r"\b(V|VB) NP to NP\b", "'s": r"NP 's NP", "of": r"NP of NP", "adjective": r"BE ADJ", "V PP": r"^NP V PREP NP", "modal": r"MODAL", "perfect": r"HAVE VBN", "command": r"^VB\b", "V to V": r"\bV to VB\b"}
O = Path(os.environ["H3_OUT"]) / "steer"; nlp = spacy.load("en_core_web_sm", exclude=["ner", "parser", "lemmatizer"]); G = [json.loads(l) for f in sorted(O.glob("gen_*.jsonl")) for l in open(f)]
T = [re.split(r"(?<=[.!?])\s|\n", g["text"].strip())[0] for g in G]; K = [key(d) for d in nlp.pipe(T, batch_size=256)]; c = defaultdict(lambda: defaultdict(int)); n = defaultdict(int); ex = defaultdict(list)
for g, t, k in zip(G, T, K):
    i = (g["sub"], g["strength"], g["dir"]); n[i] += 1; [c[i].__setitem__(p, c[i][p] + 1) for p, r in PAT.items() if re.search(r, k)]
    if g["dir"] in PAT and re.search(PAT[g["dir"]], k): ex[i].append(t)
w = csv.writer(open(O / "generated.csv", "w")); w.writerow(("subspace", "strength", "direction", "n", *PAT)); [w.writerow((*i, n[i], *(round(100 * c[i][p] / n[i], 2) for p in PAT))) for i in n]; z = ("none", 0, "none")
print(f"{len(G)} texts. % of generated sentences that have the steered structure"); H = sorted({i[:2] for i in n if i != z}); print(" " * 30 + "".join(f"{p:>10}" for p in PAT)); print(f"{'no steering':30}" + "".join(f"{100 * c[z][p] / n[z]:10.1f}" for p in PAT))
for h in H: print(f"{h[0] + ' x' + str(h[1]):30}" + "".join(f"{100 * c[(*h, p)][p] / max(1, n[(*h, p)]):10.1f}" for p in PAT))
for p in ("DO", "passive", "PO"): print(p, "|", " | ".join(ex["rank 64", 4, p][:5]))
