"""Training (Section 2). Usually started by: python code/jobs.py run train

    python train_struct.py --layers 0|...|11|joint [--smoke]       -> results/struct/ (names as in train_end.py)
Only for tests (eval_struct.py), not for training:
avg    goal = mean POS prediction after 24 other contexts with the donor's structure
shift  goal = the context's own prediction, changed by (donor-like mean / own-like mean): what is specific to the context may stay, only the structure has to change
loss = KL(goal || swapped) / KL(goal || not swapped) + W_LE * change of the words within each POS.  A and B have equal token length: token t gets token t.
"""
import tags2
import argparse, json, random, time
import torch
from alllayers import Patch
from natural import W_LE
from prep_struct import POOL, shift, tools
from steer import CODE, HOOK
from tagdas import kl


from tags import IX
CONTENT = __import__("os").environ.get("H3_CONTENT") == "1"
class Swaps:
    def __init__(self, P, T, S, goal):
        self.P, self.T, self.X, self.ok, self.memo = P, T, S["swaps"], S["ok"].to(P.dev), {}; own, don = S["own"].to(P.dev), S["don"].to(P.dev); a, b = (S[k].to(P.dev) if S.get(k) is not None else own for k in ("like_own", "like_don")); self.goal = {"single": don, "avg": b, "shift": shift(own, a, b)}[goal]
        if tags2.ON: q = P.ids("The monk's")[-1]; self.X = [dict(e, Y=tags2.split_s(e["Y"], q)) for e in self.X]             # the stored goals no longer fit: run() makes them from the real B
    @torch.no_grad()
    def acts(self, q):
        k = tuple(q)
        if k not in self.memo: z = {}; self.P.m.run_with_hooks(torch.tensor([q], device=self.P.dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(self.P.nl)]); self.memo[k] = torch.stack([z[l] for l in range(self.P.nl)])
        return self.memo[k]
    @property
    def content(self):
        """share of each token that is a content word; H3_CONTENT=1: function words are not penalised"""
        if not hasattr(self, "_ct"): self._ct = self.T.M[:, [IX[t] for t in ("NOUN", "VB", "VBD", "VBG", "VBN", "VBZ", "ADJ", "ADV", "NUM", "OTHER")]].sum(1)
        return self._ct
    def words_kl(self, p, c, b):
        """KL(words || clean words rescaled to the same POS distribution), summed, for the swap (p) and for the real B (b); within a POS nothing changed = 0"""
        def f(x):
            x, y = x.exp() * self.T.keep, c.exp() * self.T.keep; x, y = x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True); y = y * (((x @ self.T.Mt) / (y @ self.T.Mt).clamp_min(1e-9)) @ self.T.Mt.T); y = y / y.sum(-1, keepdim=True)
            z = x * (x.clamp_min(1e-12).log() - y.clamp_min(1e-12).log()); return (z * self.content).sum() if CONTENT else z.sum()
        return f(p), f(b)
    def run(self, ix, U, words=True, klw=False):
        """-> KL(goal || swapped), KL(goal || clean) per word, index of the swap, JS"""
        E = [self.X[i] for i in ix]; m = max(len(e["own"]) for e in E); J, I, S = [], [], []
        for n, e in enumerate(E):
            assert len(e["own"]) == len(e["don"]); v = self.acts(e["don"]); q, s = [], len(e["own"]) - 1
            for y in e["Y"]: I.append(n); S.append(s + len(q)); q = q + y
            J.append(((e["own"], torch.arange(len(e["own"]), device=self.P.dev)), torch.cat([v, v.new_zeros(v.shape[0], m - v.shape[1], v.shape[2])], 1), q))
        with torch.no_grad(): c = torch.log_softmax(self.P.logits(J)[0][I, S], -1); tc = self.T.tags(c, self.T.Mt)
        g = None if tags2.ON else torch.cat([self.goal[i][self.ok[i]] for i in ix]); p = torch.log_softmax(self.P.logits(J, U)[0][I, S], -1); 
        if klw:
            with torch.no_grad(): b = torch.log_softmax(self.P.logits([((e["don"], None), None, sum(e["Y"], [])) for e in E])[0][I, S], -1)          # equal length: the same positions
            if tags2.ON: g = self.T.tags(b, self.T.Mt)
            return kl(g, self.T.tags(p, self.T.Mt)), kl(g, tc), I, self.words_kl(p, c, b)
        return kl(g, self.T.tags(p, self.T.Mt)), kl(g, tc), I, self.T.words_js(p, c) if words else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--goal", default="single", choices=["single", "avg", "shift"]); ap.add_argument("--layers", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--iters", type=int, default=2400); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--data", default="struct_triples.pt"); ap.add_argument("--name", default=""); ap.add_argument("--raw", action="store_true"); ap.add_argument("--lam", type=float, default=None, help="(with --raw: lam * mean KL per word, not divided by the real B) word term = lam * KL within POS / the same KL for the real B (default: 5 * JS)"); a = ap.parse_args(); sm = a.smoke; assert not tags2.ON or a.lam is not None; t0 = time.time(); dev = "cuda"
    model, D, T = tools(dev); d, nl = model.cfg.d_model, model.cfg.n_layers; P = Patch(model, D.ids, dev); Z = torch.load(POOL / a.data, weights_only=False); KW = a.lam is not None; LAM = a.lam if KW else W_LE; wt = (lambda x, n: x[0] / (n if a.raw else x[1])) if KW else (lambda x, n: x); tr, va = Swaps(P, T, Z["train"], a.goal), Swaps(P, T, Z["val"], a.goal); n = len(tr.X); print(n, "swaps", f"{time.time() - t0:.0f}s", flush=True)
    for ly in a.layers.split(","):
        L = list(range(nl)) if ly == "joint" else [int(ly)]; rng = random.Random(a.seed); torch.manual_seed(a.seed); U = torch.randn(len(L), d, a.rank, device=dev).requires_grad_(); opt = torch.optim.Adam([U], lr=1e-2); best, stale, step = 1e9, 0, 10 if sm else 40; log, tl = [], []; f = lambda U: (lambda Q: {l: Q[i] for i, l in enumerate(L)})(torch.linalg.qr(U)[0])
        def val(u):
            with torch.no_grad(): r = [va.run(range(b, min(b + 32, len(va.X))), u, klw=KW) for b in range(0, 32 if sm else len(va.X), 32)]
            ft = float(sum(x[0].sum() for x in r) / sum(x[1].sum() for x in r)); js = float(sum(x[3][0] for x in r) / sum(x[0].numel() if a.raw else x[3][1] for x in r)) if KW else float(sum(x[3] for x in r)) / len(r); return ft + LAM * js, ft, js
        for it in range(20 if sm else a.iters):
            if it % step == 0:
                v, ft, js = val(f(U)); log.append(dict(iter=it, val_pos=ft, val_words=js, val_loss=v, train_pos=sum(q[0] for q in tl) / max(1, len(tl)), train_words=sum(q[1] for q in tl) / max(1, len(tl)))); tl = []
                if v < best - 1e-3: best, stale, keep, info = v, 0, torch.linalg.qr(U)[0].detach().clone(), dict(best_iter=it, val=v, fit=ft, words=js)
                else:
                    stale += 1
                    if stale >= 6: break
            k, c, _, js = tr.run([i + e for i in rng.sample(range(0, n, 2), 16) for e in (0, 1)], f(U), klw=KW); js = wt(js, k.numel()); opt.zero_grad(); (k.sum() / c.sum() + LAM * js).backward(); opt.step(); tl.append((float(k.detach().sum() / c.sum()), float(js.detach())))                  # both directions of 16 pairs
        info |= dict(last=it, fit_everything=val({l: None for l in L})[1]); o = CODE / __import__("os").environ.get("PROBES", "my_probes") / (("smoke_" if sm else "") + (a.name or "unnamed")) / f"seed{a.seed}"; o.mkdir(parents=True, exist_ok=True); nm = "joint" if ly == "joint" else f"layer{ly}"
        torch.save(dict(U={"natural": (keep if ly == "joint" else keep[0]).cpu()}, info={"natural": info}), o / f"{nm}.pt"); json.dump(dict(vars(a), **info), open(o / f"{nm}.info.json", "w"), indent=1); json.dump(log, open(o / f"{nm}.log.json", "w")); print(a.goal, ly, {k: round(v, 3) for k, v in info.items()}, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()
