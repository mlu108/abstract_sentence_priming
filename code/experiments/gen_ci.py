"""Generated sentences: difference from no steering, bootstrap over the 48 contexts.  python gen_ci.py joint|perlayer   (needs spaCy; Section 4.5)"""
import json,re,sys,random
MD=sys.argv[1]; sys.argv=[sys.argv[0],"x","1","1"]
import numpy as np, spacy
from harvest_pos import key
src=open(__file__.replace("gen_ci", "classify_gen")).read(); PAT=eval(src[src.index("PAT = ")+6:src.index("\nO = ")])
G=[json.loads(l) for i in (0,1,3,4) for l in open(f"results/rep/{MD}_final/steer/gen_{i}.jsonl")]; G=[x for x in G if x["sub"]=="none" or x["strength"]==4]; nlp=spacy.load("en_core_web_sm",exclude=["ner","parser","lemmatizer"]); K=[key(d) for d in nlp.pipe([re.split(r"(?<=[.!?])\s|\n",x["text"].strip())[0] for x in G],batch_size=256)]; D={}
for x,k in zip(G,K): D.setdefault((x["sub"],x["dir"]),[]).append(k)
r=np.random.default_rng(0); B=r.integers(48,size=(4000,48))
for p,pt in PAT.items():
    h=lambda k: np.array([bool(re.search(pt,q)) for q in k],float); b=h(D["none","none"]).reshape(-1,48,4).mean((0,2)); o=f"{p:10} none {100*b.mean():4.1f}%"
    for s in ("rank 64","PCA 64","random 64"): v=h(D[s,p]).reshape(48,4).mean(1); d=100*(v-b); lo,hi=np.percentile(d[B].mean(1),[2.5,97.5]); o+=f" | {s} {100*v.mean():4.1f}% diff {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
    print(o)
