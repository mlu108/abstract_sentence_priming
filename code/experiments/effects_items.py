"""Structural effect, content-word term and copying per word, for the bar plot of Section 3.2 and the sweep of lambda -> $H3_OUT/effects_{part}.pt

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
torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); Z = torch.load(POOL / "struct_equal.pt", weights_only=False); S = subspaces(dev); import csv; nl = 12; best = T.M.argmax(1); CONT = [IX[t] for t in ("NOUN", "VB", "VBD", "VBG", "VBN", "VBZ", "ADJ")]; rows = []
def js_words(p, c):
    """KL within POS per word, as Swaps.words_kl (H3_SETS runs before 2026-12-30 05:30 used JS)"""
    x, y = p.exp() * T.keep, c.exp() * T.keep; x, y = x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True); y = y * (((x @ T.Mt) / (y @ T.Mt).clamp_min(1e-9)) @ T.Mt.T); y = y / y.sum(-1, keepdim=True); return (x * (x.clamp_min(1e-12).log() - y.clamp_min(1e-12).log())).sum(-1)


"""Copying split into content words, function words and the structure markers; word shift within a POS split into content and function words"""
names = [*S, "real B"]; mk = [D.ids(" of")[0], D.ids(" to")[0], D.ids(" by")[0], D.ids("The monk's")[-1]]; ct = torch.isin(best, torch.tensor([*CONT, IX["ADV"], IX["NUM"], IX["OTHER"]], device=best.device)); soft = T.M[:, [*CONT, IX["ADV"], IX["NUM"], IX["OTHER"]]].sum(1); rows = []; G = ("content", "function", "marker")
def within(p, c): x, y = p.exp() * T.keep, c.exp() * T.keep; x, y = x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True); y = y * (((x @ T.Mt) / (y @ T.Mt).clamp_min(1e-9)) @ T.Mt.T); return x, y / y.sum(-1, keepdim=True)
import os
for part in ("seen",):
    W = Swaps(P, T, Z[part], "single"); acc = {k: [] for k in names}; SW = []
    for b in range(0, len(W.X), 64):
        E = W.X[b:b + 64]; m = max(len(e["own"]) for e in E); J, JB, I, s = [], [], [], []; mask = torch.zeros(3, len(E), T.M.shape[0], dtype=torch.bool, device=dev)
        for i, e in enumerate(E):
            v = W.acts(e["don"]); q, a0 = [], len(e["own"]) - 1
            for t in set(e["don"][1:]) - set(e["own"]):
                if t in mk: mask[2, i, t] = True
                elif int(best[t]) in CONT: mask[0, i, t] = True
                elif not ct[t] and int(best[t]) != IX["PUNCT"]: mask[1, i, t] = True
            for y in e["Y"]: I.append(i); s.append(a0 + len(q)); q = q + y
            J.append(((e["own"], torch.arange(len(e["own"]), device=dev)), torch.cat([v, v.new_zeros(nl, m - v.shape[1], 768)], 1), q)); JB.append(((e["don"], None), None, q))
        f = lambda J, U=None: torch.log_softmax(P.logits(J, U)[0][I, s], -1); c = f(J); g_ = f(JB); tg, tc = T.tags(g_, T.Mt), T.tags(c, T.Mt); M = mask[:, torch.tensor(I, device=dev)]; SW += [b + i for i in I]
        for k in names:
            p = g_ if k == "real B" else f(J, as_dict(S[k])); x, y = within(p, c); d = (x - y).abs() / 2; kw = ((x * (x.clamp_min(1e-12).log() - y.clamp_min(1e-12).log())) * soft).sum(-1); tp = T.tags(p, T.Mt)
            acc[k].append(torch.stack([(d * soft).sum(-1), (d * (1 - soft)).sum(-1), *[z for g in range(3) for z in ((c.exp() * M[g]).sum(-1), (p.exp() * M[g]).sum(-1), (y * M[g]).sum(-1), M[g].any(-1).float())], kl(tg, tp), kl(tg, tc), kw], 1).cpu())
    A = {k: torch.cat(v) for k, v in acc.items()}; B = A["real B"]; torch.save(dict(swap=torch.tensor(SW), shift={k: v[:, 0] for k, v in A.items()}, copy={k: v[:, 3] - v[:, 2] for k, v in A.items()}, has=B[:, 5] > 0, pos={k: v[:, 14] for k, v in A.items()}, posden=B[:, 15], lex={k: v[:, 16] for k, v in A.items()}), CODE / OUT / f"effects_{os.environ['H3_PART'][0]}.pt")
    def share(k, g): h = B[:, 5 + 4 * g] > 0; r = lambda a: float((a[h][:, 3 + 4 * g] - a[h][:, 2 + 4 * g]).mean()); return 100 * r(A[k]) / r(B)
    print(f"[{part}] POS explained | content-word change % (loss term) | content shift, function shift (points) | copying, share of the real B's rise: content, function, marker | sum of the two loss terms")
    for k in names[:-1]:
        a = A[k]; pos, cw = float(a[:, 14].sum() / a[:, 15].sum()), float(a[:, 16].sum() / B[:, 16].sum()); r = (part, k, 100 - 100 * pos, 100 * cw, 100 * float(a[:, 0].mean()), 100 * float(a[:, 1].mean()), *(share(k, g) for g in range(3)), pos + cw); rows.append(r); print(f"  {k:22} {r[2]:5.1f} | {r[3]:5.1f} | {r[4]:5.1f} {r[5]:5.1f} | {r[6]:5.1f} {r[7]:5.1f} {r[8]:5.1f} | {r[9]:.3f}", flush=True)
import os; csv.writer(open(CODE / OUT / f"content_{os.environ.get('H3_PART', '0/1').replace('/', 'of')}.csv", "w")).writerows([("part", "subspace", "POS explained", "content change", "content shift", "function shift", "copy content", "copy function", "copy marker", "sum"), *rows])
