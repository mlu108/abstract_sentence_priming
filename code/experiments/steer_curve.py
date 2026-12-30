"""Steering curves: effect against steering strength.   H3_END=2 H3_SETS=final H3_MODEL=joint H3_OUT=... python steer_curve.py --set 0..3   -> $H3_OUT/curve/{set}.pt, gen_{set}.jsonl

Same directions, contexts (48) and test sentences as steer_struct.py, but more strengths and 16 sampled continuations per context (768 texts per point). set 0 = trained subspace, 1-3 = random subspaces.
R[strength, s]   change of log P(the POS of every word) of the test sentences, [context, sentence]
F[strength, s]   how natural the text still is: log P per token of every generated text under the UNSTEERED model, [text]
"""
import argparse, json, random, time
import torch
import end_parts
from alllayers import Patch
from prep_equal import split
from prep_struct import tools
from sets2 import OUT, KEYS, as_dict, subspaces
from steer import CODE
SETS = [["rank 64"], ["random 64"], ["random 64, draw 22"], ["random 64, draw 23"]]; STRENGTHS = (1, 2, 3, 4, 6, 8)
ap = argparse.ArgumentParser(); ap.add_argument("--set", type=int, required=True); ap.add_argument("--n", type=int, default=16); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); assert end_parts.MODE == 2; torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); part, un = split(D); rng = random.Random(0); inv = {v: k for k, v in KEYS.items()}; M = T.M; best = M.argmax(1); names = list(KEYS); m = len(names)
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
def fluency(tx):
    """tx: token ids, 16 per context -> mean log P per token without steering"""
    J = [(ctx[i // a.n], None, o) for i, o in enumerate(tx)]; out = []
    for b in range(0, len(J), 384): out.append(P.score(J[b:b + 384]).cpu() / torch.tensor([len(o) for _, _, o in J[b:b + 384]]))
    return torch.cat(out)
def gen_ids(vals, U):
    """like generate(), but returns ids; the same random numbers for every direction and for no steering"""
    keep = []; dec = model.tokenizer.decode; model.tokenizer.decode = lambda o, **k: (keep.append(list(o)), dec(o, **k))[1]
    try: tx = generate(ctx, vals, U, 1, n=a.n)
    finally: del model.tokenizer.decode
    return tx, keep
base = pos_score(None, None); R, F, texts = {}, {}, []; add = lambda s, st, tx: texts.extend(dict(dir=s, strength=st, text=x) for x in tx); tx, ids = gen_ids(None, None); add("none", 0, tx); F[0, "none"] = fluency(ids)
if a.smoke: STRENGTHS, names = (4,), names[:2]
for k, u in subspaces(dev, SETS[a.set]).items():
    U = as_dict(u); v = proj(V, u); assert torch.allclose(pos_score([c[2] for c in ctx], U), base, atol=5e-2)
    for st in STRENGTHS:
        for i, s in enumerate(names): vals = [c[2] + st * v[i] for c in ctx]; R[st, s] = pos_score(vals, U) - base; tx, ids = gen_ids(vals, U); add(s, st, tx); F[st, s] = fluency(ids)
        print(f"  {k} strength {st}: own {sum(R[st, s].mean(0).view(m, -1).mean(1)[i] for i, s in enumerate(names)) / len(names):+.2f}, log P per token {sum(F[st, s].mean() for s in names) / len(names):+.2f} (no steering {F[0, 'none'].mean():+.2f})   {time.time() - t0:.0f}s", flush=True)
o = CODE / OUT / ("curve_smoke" if a.smoke else "curve"); o.mkdir(parents=True, exist_ok=True); torch.save(dict(R=R, F=F, names=list(KEYS), sub=SETS[a.set][0]), o / f"{a.set}.pt"); open(o / f"gen_{a.set}.jsonl", "w").writelines(json.dumps(t) + "\n" for t in texts)
