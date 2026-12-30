"""Which structures the texts of steer_curve.py have (spaCy environment, CPU).  H3_OUT=... python classify_curve.py SET   -> $H3_OUT/curve/has_{set}.npz: one array [48 contexts, 16 texts, 12 structures] per (strength, direction)"""
import json, os, re, sys
from pathlib import Path
i = sys.argv[1]; d = sys.argv[2] if len(sys.argv) > 2 else "curve"; sys.argv = [sys.argv[0], "x", "1", "1"]
import numpy as np, spacy
from harvest_pos import key
src = open(Path(__file__).with_name("classify_gen.py")).read(); PAT = eval(src[src.index("PAT = ") + 6:src.index("\nO = ")])
O = Path(os.environ["H3_OUT"]) / d; G = [json.loads(l) for l in open(O / f"gen_{i}.jsonl")]; nlp = spacy.load("en_core_web_sm", exclude=["ner", "parser", "lemmatizer"]); D = {}
for g, x in zip(G, nlp.pipe([re.split(r"(?<=[.!?])\s|\n", g["text"].strip())[0] for g in G], batch_size=512)): q = key(x); D.setdefault(f"{g['strength']}|{g['dir']}", []).append([bool(re.search(p, q)) for p in PAT.values()])
np.savez_compressed(O / f"has_{i}.npz", **{k: np.array(v).reshape(48, -1, len(PAT)) for k, v in D.items()}); z = np.load(O / f"has_{i}.npz"); print(i, len(G), {p: round(100 * z["0|none"][..., j].mean(), 1) for j, p in enumerate(PAT)})
