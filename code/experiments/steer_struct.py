"""Steering and generation (Section 4.5) -> $H3_OUT/steer/{set}.pt, gen_{set}.jsonl

Direction of structure s = mean over 150 training sentences of s - mean over all 12 structures (per layer and relative position), kept inside the subspace. The context's own value inside the subspace + strength * direction.
1 POS sequence: log P(the POS of every word) of held-out sentences of each structure, steered minus unsteered -> [direction s, sentence structure t]
2 generation: 4 sampled continuations (top-p 0.9) of each context; classify_gen.py (spaCy) finds their structure. "real prime" = a real sentence of s instead of the context.
shuffled = the same with random structure labels, same size as the real direction. Contexts: 48 held-out sentences with none of the 12 structures.
"""
import argparse, json, random, time
import torch
import end_parts
from alllayers import Patch
from prep_equal import split
from prep_struct import tools
from sets2 import OUT, KEYS, as_dict, subspaces
from steer import CODE
SETS = [["rank 32"], ["rank 64"], ["rank 128"], ["PCA 64"], ["random 64"]]
ap = argparse.ArgumentParser(); ap.add_argument("--set", type=int, required=True); a = ap.parse_args(); t0 = time.time(); assert end_parts.MODE == 2; torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); part, un = split(D); rng = random.Random(0); inv = {v: k for k, v in KEYS.items()}; M = T.M; best = M.argmax(1); names = list(KEYS); m = len(names)
hold = part["seen"] + part["unseen"]; all_ = part["train"] + part["unseen"]; test = {k: rng.sample([r for r in hold if r["key"] == v], 12) for k, v in KEYS.items()}; used = {r["text"] for v in test.values() for r in v}; build = {k: rng.sample([r for r in all_ if r["key"] == v and r["text"] not in used], 150) for k, v in KEYS.items()}; C = [r["q"] for r in rng.sample([r for r in part["seen"] if r["key"] not in inv and 9 <= len(r["q"]) <= 16], 48)]; print("never trained:", [k for k, v in KEYS.items() if v in un])
def mean(rs):
    s = 0
    for r in rs: s = s + P.ctx(r["q"])[2]; P.memo.clear(); P.__dict__.get("grid", {}).clear()
    return s / len(rs)
flat = [r for k in names for r in build[k]]; mu = torch.stack([mean(build[k]) for k in names]); V = mu - mu.mean(0); sh = flat[:]; rng.shuffle(sh); W = torch.stack([mean(sh[150 * i:150 * (i + 1)]) for i in range(m)]); W = W - W.mean(0); print(f"directions {time.time() - t0:.0f}s", flush=True)
Y = [r for k in names for r in test[k]]; yt = [sum(r["Y"], []) for r in Y]; ctx = [P.ctx(q) for q in C]; proj = lambda v, u: v if u is None else torch.einsum("slpd,lde,lfe->slpf", v, u, u)
def pos_score(vals, U):
    """vals: per context [layers, positions, d] or None -> mean over words of log P(POS), [context, sentence]"""
    J = [(c, None if vals is None else vals[i], t) for i, c in enumerate(ctx) for t in yt]; R = torch.zeros(len(C), len(Y))
    for b in range(0, len(J), 384):
        A = J[b:b + 384]; h, _ = P.logits(A, U); e, s, g, w = [], [], [], []
        for i, (c, _, _) in enumerate(A):
            p = len(c[0]) - 1
            for x in Y[(b + i) % len(Y)]["Y"]: e.append(i); s.append(p); g.append(int(best[x[0]])); w.append(b + i); p += len(x)
        lp = T.tags(torch.log_softmax(h[e, s], -1), M)[torch.arange(len(e), device=dev), torch.tensor(g, device=dev)].clamp_min(1e-6).log().cpu(); w = torch.tensor(w); R.view(-1).index_add_(0, w, lp)
    return R
def generate(ctxs, vals, U, seed, n=4, steps=18):
    gen = torch.Generator(dev).manual_seed(seed); out = [[] for _ in range(len(ctxs) * n)]
    for _ in range(steps):
        J = [(ctxs[i // n], None if vals is None else vals[i // n], o) for i, o in enumerate(out)]; h, _ = P.logits(J, U); p = torch.softmax(h[range(len(J)), [len(c[0]) + len(o) - 1 for c, _, o in J]], -1); v, ix = p.sort(-1, descending=True); v[v.cumsum(-1) - v > .9] = 0; q = ix.gather(1, torch.multinomial(v, 1, generator=gen))[:, 0].tolist(); [o.append(x) for o, x in zip(out, q)]
    return [model.tokenizer.decode(o) for o in out]
base = pos_score(None, None); R, texts = {"base": base}, []; add = lambda k, s, a_, tx: texts.extend(dict(sub=k, dir=s, strength=a_, text=x) for x in tx)
if a.set == 0:
    [add("none", "none", 0, generate(ctx, None, None, s)) for s in range(4)]
    for s in names: pr = [P.ctx(r["q"]) for r in rng.sample(build[s], 48)]; add("real prime", s, 0, generate(pr, None, None, 1)); old, ctx[:] = ctx[:], pr; R["real prime", s] = pos_score(None, None) - base; ctx[:] = old
for k, u in subspaces(dev, SETS[a.set]).items():
    U = as_dict(u); Vi, Wi = proj(V, u), proj(W, u); Wi = Wi * (Vi.flatten(1).norm(dim=1) / Wi.flatten(1).norm(dim=1))[:, None, None, None]; assert torch.allclose(pos_score([c[2] for c in ctx], U), base, atol=5e-2)
    for kind, v in (("", Vi), (" shuffled", Wi)):
        for st in (1, 2, 4):
            if kind and st != 2: continue
            for i, s in enumerate(names):
                vals = [c[2] + st * v[i] for c in ctx]; R[k + kind, st, s] = pos_score(vals, U) - base
                if st > 1: add(k + kind, s, st, generate(ctx, vals, U, 1))
            H = torch.stack([R[k + kind, st, s].mean(0).view(m, -1).mean(1) for s in names]); c = H - H.mean(0) - H.mean(1, keepdim=True) + H.mean(); off = ~torch.eye(m, dtype=torch.bool); print(f"  {k + kind:26} strength {st}: own structure {H.diag().mean():+.2f}, others {H[off].mean():+.2f} log P of the POS sequence; own best (centred) {int((c.argmax(1) == torch.arange(m)).sum())}/{m}   {time.time() - t0:.0f}s", flush=True)
o = CODE / OUT / "steer"; o.mkdir(parents=True, exist_ok=True); torch.save(dict(R=R, names=names), o / f"{a.set}.pt"); open(o / f"gen_{a.set}.jsonl", "w").writelines(json.dumps(t) + "\n" for t in texts)
