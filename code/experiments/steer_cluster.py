"""Steering with CLUSTERS found without labels.   H3_END=2 H3_SETS=final H3_MODEL=joint H3_OUT=results/steer_cluster python steer_cluster.py --job 0..8   (python code/jobs.py run cluster_steer)  -> $H3_OUT/points/{job}.pt, gen_{job}.jsonl

Contexts, test sentences, both measures and the sampling are those of steer_curve.py (its code is run up to the first measurement). Only the directions change:
labels     mean of the natural training sentences of structure s minus the mean over structures (the direction of the report)
clusters   k-means (8 groups, no labels) on the 512 invented sentences of cluster_layers.py, trained subspace, layer 9, mean over the words; direction = mean of the cluster minus mean of all clusters. A cluster is NAMED after the structure it matches best.
natural    k-means (12 groups, no labels) on the natural training sentences, same place, mean of every sentence length removed
nouns      as clusters, but layer 0, where the clusters are the sets of nouns: should not change the structure
Every direction is projected on the subspace and gets the length of the `labels` direction of the same structure (nouns: their mean length), so strengths are comparable.
Bands: the same directions, but added in layers 0-2, 3-5, 6-8 or 9-11 only.
The invented "active" sentences are perfects (The monk has sold the hat), so their cluster is tested on the perfect."""
import sys, json
from pathlib import Path
JOBS = [("labels", "rank 64", 0), ("clusters", "rank 64", 0), ("natural", "rank 64", 0), ("nouns", "rank 64", 0), ("clusters", "random 64", 0), ("clusters", "random 64, draw 22", 0), ("clusters", "random 64, draw 23", 0), ("labels", "rank 64", 1), ("clusters", "rank 64", 1)]
job = int(sys.argv[sys.argv.index("--job") + 1]); smoke = "--smoke" in sys.argv; kind, space, bands = JOBS[job]; sys.argv = [sys.argv[0], "--set", "0", "--n", "2" if smoke else "16"]
src = Path(__file__).with_name("steer_curve.py").read_text(); exec(src[:src.index("base = pos_score")])
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
S8 = ["perfect", "passive", "DO", "PO", "'s", "of", "V PP", "modal"]; unit = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-9); km = lambda x, k: KMeans(k, n_init=20, random_state=0).fit_predict(unit(x).cpu().double().numpy())
def named(c, y, names_):
    """cluster number -> name: the one-to-one matching with most sentences"""
    N = np.array([[np.sum((c == i) & (y == s)) for s in names_] for i in range(len(names_))]); i, j = linear_sum_assignment(-N); share = {names_[b]: round(N[a, b] / N[a].sum(), 2) for a, b in zip(i, j)}; print(kind, "ARI", round(adjusted_rand_score(y, c), 3), "| share of the cluster with its name:", share, flush=True); return {names_[b]: a for a, b in zip(i, j)}, share
trained = subspaces(dev, ["rank 64"])["rank 64"]; u = subspaces(dev, [space])[space]; VL = {s: V[i] for i, s in enumerate(names)}; info = {}
centre = lambda seqs, c, k: (lambda m_: m_ - m_.mean(0))(torch.stack([mean([dict(q=q) for q, g in zip(seqs, c) if g == j]) for j in range(k)]))
if kind == "labels": DIR = {s: VL[s] for s in S8}
elif kind == "natural":
    q = [r["q"] for r in flat]; y = np.array([inv[r["key"]] for r in flat]); x = torch.stack([P.ctx(z)[3][9] for z in q]); P.memo.clear(); P.__dict__.get("grid", {}).clear(); ln = np.array([len(z) for z in q])
    for v in np.unique(ln): i = torch.from_numpy(ln == v).to(dev); x[i] -= x[i].mean(0)
    c = km(x @ trained[9], 12); to, info = named(c, y, names); W12 = centre(q, c, 12); DIR = {s: W12[to[s]] for s in names}
else:
    z = torch.load(CODE / "results/cluster_layers/synth_0.pt", weights_only=False); q = [D.ids(t) for t in z["text"]]
    print("ARI by layer, structure:", [round(adjusted_rand_score(z["groups"]["structure"][1], km(z["coords"]["ctx_mean", l], 8)), 2) for l in range(12)])
    if kind == "clusters": c = km(z["coords"]["ctx_mean", 9], 8); y = np.array([{"active": "perfect"}.get(s, s) for s in z["groups"]["structure"][1]]); order = S8
    else: c = km(z["coords"]["ctx_mean", 0], 8); y = np.array("monk pilot farmer doctor artist soldier teacher chef".split())[z["groups"]["nouns"][1]]; order = "monk pilot farmer doctor artist soldier teacher chef".split()
    to, info = named(c, y, order); W8 = centre(q, c, 8); DIR = {s: W8[to[s]] for s in order}
one = lambda v: proj(v[None], u)[0]; size = {s: one(VL[s]).norm() for s in names}; avg = torch.stack([size[s] for s in S8]).mean(); raw = {s: one(v).norm() for s, v in DIR.items()}
cosine = {s: round(float((one(DIR[s]) * one(VL[s])).sum() / raw[s] / size[s]), 2) for s in DIR if s in VL}; print("own size / size of the labelled direction:", {s: round(float(raw[s] / size.get(s, avg)), 2) for s in DIR}, "| cosine with the labelled direction:", cosine, flush=True); DIR = {s: one(v) * size.get(s, avg) / raw[s] for s, v in DIR.items()}
BANDS = {f"layers {a_}-{a_ + 2}": range(a_, a_ + 3) for a_ in (0, 3, 6, 9)} if bands else {"all": range(12)}; ST = (4,) if bands or smoke else (2, 4, 6); U = as_dict(u)
base = pos_score(None, None); R, F, texts = {}, {}, []; tx, ids = gen_ids(None, None); F[0, "none"] = fluency(ids); texts += [dict(dir="none", strength=0, text=x) for x in tx]; assert torch.allclose(pos_score([c_[2] for c_ in ctx], U), base, atol=5e-2)
for b, L in BANDS.items():
    ub = {l: U[l] for l in L}
    for st in ST:
        for s in list(DIR)[:2 if smoke else None]: vals = [c_[2] + st * DIR[s] for c_ in ctx]; R[st, b, s] = pos_score(vals, ub) - base; tx, ids = gen_ids(vals, ub); texts += [dict(dir=f"{b}|{s}", strength=st, text=x) for x in tx]; F[st, b, s] = fluency(ids)
        print(f"  {kind} {space} {b} strength {st}   {time.time() - t0:.0f}s", flush=True)
o = CODE / OUT / ("smoke" if smoke else "points"); o.mkdir(parents=True, exist_ok=True); torch.save(dict(R=R, F=F, names=names, dirs=list(DIR), kind=kind, space=space, bands=bands, info=info, cosine=cosine), o / f"{job}.pt"); open(o / f"gen_{job}.jsonl", "w").writelines(json.dumps(t) + "\n" for t in texts); print("written")
