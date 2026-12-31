"""Earlier cluster test, all layers joined (replaced in the report by cluster_layers.py) -> $H3_OUT/cluster.{pt,csv}

Held-out sentences of 12 structures (sets2.KEYS), 9-13 tokens; the mean of every length is removed (length must not help).
context   a real context sentence projected into the subspace: mean over its tokens and its last token, all 12 layers
next      the state at the first word of a FIXED next sentence (" The", " They", " It"), so that any grouping comes from the context before it
patched   the same state, but the context has ANOTHER structure and only the subspace comes from the donor. Centroids come from real contexts (other sentences): is it closest to the donor's structure or its own?
Scores: nearest centroid, 5 folds (chance 1/12); silhouette by structure (0 = no clusters); k-means with 12 clusters against the structures (ARI: 0 = chance, 1 = perfect).
"""
import csv, os, random
import numpy as np, torch
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from alllayers import Patch
from prep_equal import split
from prep_struct import tools
from sets2 import OUT, KEYS, subspaces
from steer import CODE, HOOK
torch.set_grad_enabled(False); dev = "cuda"; model, D, _ = tools(dev); P = Patch(model, D.ids, dev); nl = 12; S = subspaces(dev); W0 = os.environ["H3_SETS"]; ALL = "final" if W0.startswith("final") else "all"; LAY = int((CODE / f"results/{os.environ['H3_MODEL']}_layer.txt").read_text()); assert W0 == ALL or LAY < 11
os.environ["H3_SETS"] = ALL; READ = subspaces(dev); os.environ["H3_SETS"] = W0
if W0 in ("layer", "finalL"):                                                          # swap at one layer; the next word can only show it in LATER layers: read it there, in the subspaces of those layers
    for k, u in READ.items(): u = torch.eye(768, device=dev).repeat(12, 1, 1) if u is None else u.clone(); u[:LAY + 1] = 0; READ[k] = u
part, un = split(D); inv = {v: k for k, v in KEYS.items()}; G = {}
for r in part["seen"] + part["unseen"]:
    if r["key"] in inv and 9 <= len(r["q"]) <= 13: G.setdefault(inv[r["key"]], []).append(r)
rng = random.Random(0); N = [k for k in KEYS if len(G.get(k, [])) >= 30]; n = min(80, min(len(G[k]) for k in N)); C = [r for k in N for r in rng.sample(G[k], n)]; y = np.repeat(np.arange(len(N)), n); L = np.array([len(r["q"]) for r in C]); print(f"{len(N)} structures x {n} held-out sentences:", {k: len(G.get(k, [])) for k in KEYS}, "never trained:", [k for k in N if KEYS[k] in un])
ST = [D.ids(s) for s in (" The", " They", " It")]; assert all(len(s) == 1 for s in ST)
def states(ctx, donors=None, u=None):
    """-> context tokens' activations (list), and [sentence, layer, d] at the first word of the next sentence (mean over the three, each minus its own mean later)"""
    out = torch.zeros(len(ctx), len(ST), nl, 768)
    for k, s in enumerate(ST):
        for b in range(0, len(ctx), 256):
            A = ctx[b:b + 256]; T = max(map(len, A)) + 1; x = torch.zeros(len(A), T, dtype=torch.long, device=dev); e = torch.tensor([len(q) for q in A], device=dev); z = {}; m = torch.zeros(len(A), T, 1, device=dev)
            for i, q in enumerate(A): x[i, :len(q) + 1] = torch.tensor(q + s, device=dev); m[i, 1:len(q)] = 1
            V = None if donors is None else torch.stack([torch.nn.functional.pad(d, (0, 0, 0, T - d.shape[1])) for d in donors[b:b + 256]])
            def hk(l):
                def f(h, hook):
                    if V is not None: d = V[:, l] - h; h = h + m * (d if u is None else d @ u[l] @ u[l].T)
                    z[l] = h[torch.arange(len(A)), e]; return h
                return f
            model.run_with_hooks(x, return_type=None, fwd_hooks=[(HOOK(l), hk(l)) for l in range(nl)]); out[b:b + len(A), k] = torch.stack([z[l] for l in range(nl)], 1).cpu()
    return (out - out.mean(0)).mean(1) if donors is None else out
def acts(q): z = {}; model.run_with_hooks(torch.tensor([q], device=dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(nl)]); return torch.stack([z[l] for l in range(nl)])
H = [acts(r["q"]) for r in C]; ctx = torch.stack([torch.stack([h[:, 1:].mean(1), h[:, -1]]) for h in H]); nxt_raw = states([r["q"] for r in C], [h for h in H], torch.zeros(nl, 768, 1, device=dev)); mu = nxt_raw.mean(0); nxt = (nxt_raw - mu).mean(1)
def coords(v, u): """[n, .., layer, d] -> [n, features], every layer the same total variance"""; v = v.to(dev).float(); p = v if u is None else torch.einsum("...ld,ldr->...lr", v, u); return p
def flat(p, ref=None): r = p if ref is None else ref; c = r.mean(0, keepdim=True); s = (r - c).pow(2).sum(-1, keepdim=True).mean(0, keepdim=True).sqrt().clamp_min(1e-9); return ((p - c) / s).flatten(1).cpu().numpy()
def nolen(X): X = X.copy(); [X.__setitem__(L == l, X[L == l] - X[L == l].mean(0)) for l in np.unique(L)]; return X
unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-9)
def near(X, y, Z): c = np.stack([X[y == k].mean(0) for k in range(len(N))]); return (unit(Z) @ unit(c).T).argmax(1)
def score(X): p = np.zeros(len(y), int); [p.__setitem__(te, near(X[tr], y[tr], X[te])) for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)]; return 100 * (p == y).mean(), silhouette_score(unit(X), y), np.mean([adjusted_rand_score(y, KMeans(len(N), n_init=5, random_state=s).fit_predict(unit(X))) for s in range(3)]), p
order = [(i, rng.choice([j for j in range(len(C)) if y[j] != y[i] and L[j] == L[i]])) for i in range(len(C))]; own = np.array([y[j] for _, j in order]); rows, keep = [], dict(names=N, y=y, own=own, length=L); half = np.arange(len(C)) % 2 == 0
print(f"chance {100 / len(N):.0f}%.  context | next: nearest centroid %, silhouette, ARI.  patched: % closest to the donor's structure, % to the context's own")
for k, u in S.items():
    a, b = nolen(flat(coords(ctx, u).transpose(1, 2).flatten(2))), nolen(flat(coords(nxt, READ[k]))); s1, s2 = score(a), score(b); pt = (states([C[j]["q"] for _, j in order], [H[i] for i, _ in order], u) - mu).mean(1); v = READ[k]; r = coords(nxt, v); Z = flat(coords(pt, v), r); R = flat(r); hit = np.zeros(len(C), int)
    for h in (half, ~half): hit[~h] = near(R[h], y[h], Z[~h])                                                                            # centroids: real contexts of the other half
    d, o = 100 * (hit == y).mean(), 100 * (hit == own).mean(); rows.append((k, *s1[:3], *s2[:3], d, o)); print(f"  {k:24} context {s1[0]:3.0f}% {s1[1]:+.3f} {s1[2]:.2f}  |  next {s2[0]:3.0f}% {s2[1]:+.3f} {s2[2]:.2f}  |  patched: donor {d:3.0f}%, own {o:3.0f}%", flush=True)
    if k in ("rank 64", "PCA 64", "whole activation"): keep[k] = dict(context=TSNE(random_state=0, metric="cosine", init="random", perplexity=30).fit_transform(a), next=TSNE(random_state=0, metric="cosine", init="random", perplexity=30).fit_transform(b), patched=TSNE(random_state=0, metric="cosine", init="random", perplexity=30).fit_transform(Z), confusion=np.array([[((s1[3] == j) & (y == i)).sum() for j in range(len(N))] for i in range(len(N))]))
torch.save(keep, CODE / OUT / "cluster.pt"); csv.writer(open(CODE / OUT / "cluster.csv", "w")).writerows([("subspace", "context centroid", "silhouette", "ARI", "next centroid", "silhouette", "ARI", "patched: donor", "patched: own"), *rows])
