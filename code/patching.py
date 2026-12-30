"""Rank-k interchange on the prime, batched. `resid_pre` of every layer, prime tokens only (incl. its period)."""
from collections import defaultdict
import numpy as np
import torch

HOOK = "blocks.{}.hook_resid_pre".format


class Patcher:
    def __init__(self, model, items, device):
        self.m, self.I, self.dev, self.L = model, items, device, model.cfg.n_layers
        self._src = {}

    @torch.no_grad()
    def source(self, cid, form):
        """[layers, prime tokens, d] of an unpatched run. The model is causal, so the target does not matter."""
        if (cid, form) not in self._src:
            ids = self.I.ids(self.I.primes[cid][form].strip().rstrip(".") + ".")
            keep = {}
            hooks = [(HOOK(l), lambda x, hook, l=l: keep.__setitem__(l, x[0].detach().clone())) for l in range(self.L)]
            self.m.run_with_hooks(torch.tensor([ids], device=self.dev), fwd_hooks=hooks, return_type=None)
            self._src[cid, form] = torch.stack([keep[l] for l in range(self.L)])
        return self._src[cid, form]

    def run(self, jobs, U=None):
        """jobs: [(cid, form, tid, source)], source = (cid, form) or None for no patch.
        U: {layer: [d, k]}. Returns, per job, {1: log-probs after X, 2: log-probs after is}."""
        enc = [self.I.ids(self.I.text(c, f, t)) for c, f, t, _ in jobs]
        plen = [self.I.prime_len(c, f) for c, f, _, _ in jobs]
        buckets, out = defaultdict(list), [None] * len(jobs)
        for i, e in enumerate(enc):
            buckets[len(e), plen[i], jobs[i][3] is None].append(i)
        for (_, n, clean), ix in buckets.items():
            hooks = []
            if not clean:
                src = torch.stack([self.source(*jobs[i][3]) for i in ix])       # [B, L, n', d]
                if src.shape[2] != n:
                    raise ValueError("source and destination primes differ in length")
                for l in sorted(U):                                             # only the layers of the probe
                    def swap(x, hook, l=l):
                        d = src[:, l] - x[:, :n]
                        return torch.cat([x[:, :n] + (d @ U[l]) @ U[l].T, x[:, n:]], 1)
                    hooks.append((HOOK(l), swap))
            x = torch.tensor([enc[i] for i in ix], device=self.dev)
            logits = self.m.run_with_hooks(x, fwd_hooks=hooks, return_type="logits")[:, -2:].float()
            lp = torch.log_softmax(logits, -1)
            for b, i in enumerate(ix):
                out[i] = {1: lp[b, 0], 2: lp[b, 1]}
        return out


def other(form):
    return "PAS" if form == "ACT" else "ACT"


def js(p, q, banned):
    """Jensen-Shannon divergence of two next-token distributions outside `banned` (the v2 LE term)."""
    keep = torch.ones(p.shape[0], dtype=torch.bool, device=p.device); keep[banned] = False
    p, q = torch.log_softmax(p[keep], 0), torch.log_softmax(q[keep], 0)
    m = torch.logaddexp(p, q) - np.log(2)
    return .5 * ((p.exp() * (p - m)).sum() + (q.exp() * (q - m)).sum())


def load_U(folder, layers, device, rank=1, layer=None):
    """layer: the one layer of a single-layer probe; None = all layers."""
    return {l: torch.tensor(np.load(f"{folder}/U_layer{l}_rank{rank}_DAS_ACTPAS.npy"), device=device).float() for l in (range(layers) if layer is None else [layer])}
