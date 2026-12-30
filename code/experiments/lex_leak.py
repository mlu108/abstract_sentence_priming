"""Lexical leakage (Section 3.2) -> $H3_OUT/lex_leak.csv

POS explained     % of the change of the POS prediction to that after the real B                                        (should be high)
word change       JS between the word probabilities within each POS, swapped against not swapped (the loss term), as % of what the real B does      (low)
donor words       change of log P(the content words of the donor B) in the next sentence, as % of what the real B does: does the swap COPY B's words?       (low; the loss term does not look at the direction of the change)
word identity     can a token's word be read from its coordinates in the subspace? 100 frequent nouns, verbs, adjectives, 20 sentences each, nearest centroid, held out; chance 1%; mean over layers 1-11       (low)
"""
import tags2
import csv, random, torch
from collections import defaultdict
from alllayers import Patch
from prep_equal import split
from prep_struct import POOL, tools
from sets2 import OUT, as_dict, subspaces
from steer import CODE, HOOK
from tagdas import kl
from tags import IX
from train_struct import Swaps
torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); Z = torch.load(POOL / "struct_equal.pt", weights_only=False); S = subspaces(dev); nl = 12; best = T.M.argmax(1); CONT = [IX[t] for t in ("NOUN", "VB", "VBD", "VBG", "VBN", "VBZ", "ADJ")]; rows = []
def js_words(p, c):
    """KL within POS per word, as Swaps.words_kl (H3_SETS runs before 2026-12-30 05:30 used JS)"""
    x, y = p.exp() * T.keep, c.exp() * T.keep; x, y = x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True); y = y * (((x @ T.Mt) / (y @ T.Mt).clamp_min(1e-9)) @ T.Mt.T); y = y / y.sum(-1, keepdim=True); return (x * (x.clamp_min(1e-12).log() - y.clamp_min(1e-12).log())).sum(-1)
R = defaultdict(lambda: 0)
for part in ("seen", "unseen"):
    W = Swaps(P, T, Z[part], "single"); acc = {k: torch.zeros(len(W.X), 4) for k in [*S, "real B"]}
    for b in range(0, len(W.X), 64):
        E = W.X[b:b + 64]; m = max(len(e["own"]) for e in E); J, JB, I, s, mask = [], [], [], [], torch.zeros(len(E), T.M.shape[0], dtype=torch.bool, device=dev)
        for i, e in enumerate(E):
            v = W.acts(e["don"]); q, a0 = [], len(e["own"]) - 1; words = {t for t in e["don"][1:] if int(best[t]) in CONT} - set(e["own"]); mask[i, list(words)] = True
            for y in e["Y"]: I.append(i); s.append(a0 + len(q)); q = q + y
            J.append(((e["own"], torch.arange(len(e["own"]), device=dev)), torch.cat([v, v.new_zeros(nl, m - v.shape[1], 768)], 1), q)); JB.append(((e["don"], None), None, q))
        f = lambda J, U=None: torch.log_softmax(P.logits(J, U)[0][I, s], -1); c, g = f(J), f(JB); tc, tg = T.tags(c, T.Mt), T.tags(g, T.Mt); ii = torch.tensor(I, device=dev); has = mask.any(1)[ii].float(); mass = lambda p: torch.where(mask[ii], p, torch.full_like(p, -1e9)).logsumexp(-1); m0 = mass(c)
        for k in acc: p = g if k == "real B" else f(J, as_dict(S[k])); acc[k].index_add_(0, ii.cpu() + b, torch.stack([kl(tg, T.tags(p, T.Mt)), kl(tg, tc), js_words(p, c), torch.where(has > 0, mass(p) - m0, 0 * m0)], 1).cpu())
    h = len(W.X) // 2; B = torch.randint(h, (1000, h), generator=torch.Generator().manual_seed(0)); acc = {k: v.view(-1, 2, 4).sum(1) for k, v in acc.items()}; rb = acc["real B"]; print(f"\n[{part}] {2 * h} swaps; real B raises log P of its own words by {float(rb[:, 3].sum() / sum(len(e['Y']) for e in W.X)):+.2f} per position")
    for k, v in acc.items():
        if k == "real B": continue
        line = f"  {k:24}"
        for nm, q in (("POS explained", lambda i: 100 * (1 - v[i][..., 0].sum(-1) / v[i][..., 1].sum(-1))), ("word change", lambda i: 100 * v[i][..., 2].sum(-1) / rb[i][..., 2].sum(-1)), ("donor words", lambda i: 100 * v[i][..., 3].sum(-1) / rb[i][..., 3].sum(-1))): lo, hi = torch.quantile(q(B), torch.tensor([.025, .975])).tolist(); x = float(q(torch.arange(h))); rows.append((part, k, nm, x, lo, hi)); line += f"{nm} {x:5.1f} [{lo:.0f}, {hi:.0f}]   "
        print(line, flush=True)
part_, _ = split(D); occ = defaultdict(list); rng = random.Random(0)
for r in part_["seen"] + part_["unseen"]:
    for j, t in enumerate(r["q"]):
        if j > 1 and int(best[t]) in CONT and model.tokenizer.decode([t])[0] == " ": occ[t].append((r["q"], j))
ws = sorted([t for t, v in occ.items() if len({tuple(q) for q, _ in v}) >= 20], key=lambda t: -len(occ[t]))[:100]; X = torch.zeros(len(ws), 20, nl, 768)
for i, t in enumerate(ws):
    for n, (q, j) in enumerate(rng.sample(occ[t], 20)): z = {}; model.run_with_hooks(torch.tensor([q[:j + 1]], device=dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0, j].cpu())) for l in range(nl)]); X[i, n] = torch.stack([z[l] for l in range(nl)])
print(f"\nword identity: {len(ws)} words, chance {100 / len(ws):.0f}%")
for k, u in S.items():
    a = []
    for l in [l for l in range(1, nl) if u is None or u[l].any()]: x = X[:, :, l].to(dev); x = x if u is None else x @ u[l]; x = x - x.mean((0, 1)); c = torch.nn.functional.normalize(x[:, :15].mean(1), dim=-1); a.append(float((torch.nn.functional.normalize(x[:, 15:], dim=-1) @ c.T).argmax(-1).eq(torch.arange(len(ws), device=dev)[:, None]).float().mean()) * 100)
    a = a or [float('nan')]; rows.append(("words", k, "word identity", sum(a) / len(a), min(a), max(a))); print(f"  {k:24} {sum(a) / len(a):5.1f}%   by layer 1-11: " + " ".join(f"{v:.0f}" for v in a), flush=True)
csv.writer(open(CODE / OUT / "lex_leak.csv", "w")).writerows([("part", "subspace", "measure", "value", "lo", "hi"), *rows])
