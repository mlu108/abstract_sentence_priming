"""Specificity (Section 3.3): does the swap bring in the donor's OWN structure? -> $H3_OUT/align{part}.{pt,csv}

1 On the held-out swaps of prep_struct.py ("seen" / "unseen" structures): POS alignment (% of the change to B's POS prediction that the swap makes; % of words whose most likely POS becomes B's, where A and B differ)
  and lexical change (JS between the word probabilities WITHIN each POS, swapped against not swapped; "real B" = what B itself does).  Good: high, high, low.
2 Heatmap: does the swap move the prediction towards the donor's structure MORE than towards others? 12 structures, the same 96 next sentences for all.
  row = structure of the donor (only its subspace, put into contexts of other structures); column = structure of 16 REAL contexts; value = correlation of the two changes of the POS prediction (each minus the mean over structures).
"""
import tags2
import csv, json, os, random, torch
from alllayers import Patch
from prep_equal import split
from prep_struct import POOL, tools
from sets2 import OUT, KEYS, as_dict as UU, subspaces
from steer import CODE
from tagdas import kl
from train_struct import Swaps
torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); Z = torch.load(POOL / "struct_equal.pt", weights_only=False); nl = 12; ld = lambda f: torch.load(CODE / f)["U"]["natural"].to(dev)
S = subspaces(dev); rows = []
def js_words(p, c):
    """per word; as Tag.words_js without the final mean"""
    q, r = p.exp() * T.keep, c.exp() * T.keep; q, r = q / q.sum(-1, keepdim=True), r / r.sum(-1, keepdim=True); s = (q @ T.Mt) / (r @ T.Mt).clamp_min(1e-9); r = r * (s @ T.Mt.T); r = r / r.sum(-1, keepdim=True); m = (q + r) / 2; f = lambda a: (a * (a.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1); return (f(q) + f(r)) / 2
for part in ("seen", "unseen"):
    W = Swaps(P, T, Z[part], "single"); n = len(W.X); B = torch.randint(n // 2, (1000, n // 2), generator=torch.Generator().manual_seed(0)); print(f"\n[{part} structures] {n} swaps"); acc = {k: torch.zeros(n, 5) for k in [*S, "real B"]}
    for b in range(0, n, 64):
        E = W.X[b:b + 64]; m = max(len(e["own"]) for e in E); J, JB, I, s = [], [], [], []
        for i, e in enumerate(E):
            v = W.acts(e["don"]); q, a0 = [], len(e["own"]) - 1
            for y in e["Y"]: I.append(b + i); s.append((i, a0 + len(q))); q = q + y
            J.append(((e["own"], torch.arange(len(e["own"]), device=dev)), torch.cat([v, v.new_zeros(nl, m - v.shape[1], 768)], 1), q)); JB.append(((e["don"], None), None, q))
        x, y = map(list, zip(*s)); f = lambda J, U=None: torch.log_softmax(P.logits(J, U)[0][x, y], -1); c, g = f(J), f(JB); tc, tg = T.tags(c, T.Mt), T.tags(g, T.Mt); dif = tc.argmax(-1) != tg.argmax(-1); den = kl(tg, tc); I = torch.tensor(I)
        for k in acc: p = g if k == "real B" else f(J, UU(S[k])); tp = T.tags(p, T.Mt); acc[k].index_add_(0, I, torch.stack([kl(tg, tp), den, (dif & (tp.argmax(-1) == tg.argmax(-1))).float(), dif.float(), js_words(p, c)], 1).cpu())
    cnt = torch.tensor([len(e["Y"]) for e in W.X]).float()
    for k, v in acc.items():
        v = v.view(-1, 2, 5).sum(1); w = cnt.view(-1, 2).sum(1); q = lambda x: x.sum(-1); ms = {"POS explained": lambda i: 100 * (1 - q(v[i][..., 0]) / q(v[i][..., 1])), "top POS": lambda i: 100 * q(v[i][..., 2]) / q(v[i][..., 3]), "word change": lambda i: 1000 * q(v[i][..., 4]) / q(w[i])}; line = f"  {k:18}"
        for nm, h in ms.items(): lo, hi = torch.quantile(h(B), torch.tensor([.025, .975])).tolist(); z = float(h(torch.arange(n // 2))); rows.append((part, k, nm, z, lo, hi)); line += f"{nm} {z:6.1f} [{lo:.1f}, {hi:.1f}]   "
        print(line, flush=True)
# --- heatmap
part_, un = split(D); G = {}
for r in part_["seen"] + part_["unseen"]: G.setdefault(r["key"], []).append(r)
N = [k for k, v in KEYS.items() if len(G.get(v, [])) >= 36]; print("\nheatmap structures (held-out sentences):", {k: (len(G.get(v, [])), "never trained" if v in un else "") for k, v in KEYS.items()}); rng = random.Random(1); Y, C, DN = [], {}, {}
for k in N: s = rng.sample(G[KEYS[k]], 36); Y += s[:8]; C[k] = s[8:24]; DN[k] = s[24:36]
Yw = [[D.ids(" " + w) for w in r["text"].split()[:12]] for r in Y]; Yw = [tags2.split_s(y, D.ids("The monk's")[-1])[:12] for y in Yw]; m = len(N); nT = T.Mt.shape[1]
def pred(ctx, U=None):
    """[(own q, donor values or None)] -> mean POS prediction on every Y [Y, 12, tags], with NaN where there is no word"""
    out = torch.zeros(len(Y), 12, nT, device=dev); num = torch.zeros(len(Y), 12, 1, device=dev); J = [(c, i) for c in ctx for i in range(len(Y))]
    for b in range(0, len(J), 256):
        A = J[b:b + 256]; L = max(len(c[0]) for c, _ in A); jobs, e, s, w = [], [], [], []
        for n_, ((q, v), i) in enumerate(A):
            t = []
            for k, y in enumerate(Yw[i]): e.append(n_); s.append(len(q) - 1 + len(t)); w.append((i, k)); t = t + y
            jobs.append(((q, torch.arange(len(q), device=dev)), None if v is None else torch.cat([v, v.new_zeros(nl, L - v.shape[1], 768)], 1), t))
        p = T.tags(torch.log_softmax(P.logits(jobs, U)[0][e, s], -1), T.Mt); x, y = map(lambda z: torch.tensor(z, device=dev), zip(*w)); out.index_put_((x, y), p, accumulate=True); num.index_put_((x, y), torch.ones(len(w), 1, device=dev), accumulate=True)
    return out / num
ref = [torch.stack([pred([(r["q"], None) for r in C[k][h::2]]) for k in N]) for h in (0, 1)]; ok = ~torch.isnan(ref[0][0, ..., 0]); wt = ((ref[0] + ref[1]) / 2).mean(0)[ok]
def eff(p): l = p[:, ok].clamp_min(1e-5).log(); l = l - l.mean(0); return l - (l * wt).sum(-1, keepdim=True)
cor = lambda a, b: torch.einsum("iwt,jwt,wt->ij", a, b, wt) / torch.sqrt(torch.einsum("iwt,iwt,wt->i", a, a, wt)[:, None] * torch.einsum("jwt,jwt,wt->j", b, b, wt)[None]); full = eff((ref[0] + ref[1]) / 2); H = {"real contexts (half against half)": cor(eff(ref[0]), eff(ref[1]))}; val = Swaps(P, T, Z["val"], "single"); r2 = random.Random(2); pairs = {k: [] for k in N}
neu = [r["q"] for k in N for r in C[k]]
for k in N:                                                                                                                      # donors of k into contexts of the other structures; nearest token when lengths differ
    own = {tuple(r["q"]) for r in C[k]}
    for d in DN[k]: a = min(r2.sample([q for q in neu if tuple(q) not in own], 40), key=lambda q: abs(len(q) - len(d["q"]))); h = val.acts(d["q"]); n_, m_ = len(a) - 1, len(d["q"]) - 1; pairs[k].append((a, h[:, [0] + [1 + int(t * (m_ - 1) / (n_ - 1) + .5) for t in range(n_)]]))
clean = torch.stack([pred([(a, None) for a, _ in pairs[k]]) for k in N])
for s in S:
    sw = torch.stack([pred(pairs[k], UU(S[s])) for k in N]); e = (lambda l: (lambda q: q - (q * wt).sum(-1, keepdim=True))(l - l.mean(0)))(sw[:, ok].clamp_min(1e-5).log() - clean[:, ok].clamp_min(1e-5).log()); H[s] = cor(e, full)
off = ~torch.eye(m, dtype=torch.bool)
for k, h in H.items(): h = h.cpu(); H[k] = h; print(f"  {k:34} own structure r {h.diag().mean():+.2f}, other structures {h[off].mean():+.2f}, own is the best match {int((h.argmax(1) == torch.arange(m)).sum())}/{m}")
torch.save(dict(H=H, names=N, unseen=[KEYS[k] in un for k in N]), CODE / OUT / f"align{os.environ.get('H3_PART', '')[:1]}.pt"); csv.writer(open(CODE / OUT / f"align{os.environ.get('H3_PART', '')[:1]}.csv", "w")).writerows([("structures", "subspace", "measure", "value", "lo", "hi"), *rows])
