"""Alignment "five parts + final punctuation": the last punctuation is its own group instead of being averaged with the last words (see slot_align.py).

    H3_END=2: "nearest token", no averages: each token of A takes the value of ONE token of B, at the same relative position (first token never changed, last token gets the last token)
    H3_END=1 python end_parts.py alllayers --mode saved ...      runs a test script with the new alignment;   H3_END=0: unchanged (five parts)

Groups: 0 = first token (never changed), 1-5 = equal parts of the words, 6 = final punctuation. A group that a sentence lacks (fewer than five tokens, no punctuation) takes the value of the group before it.
"""
import importlib, os, sys
import torch
import alllayers
from natural import SEG
from steer import HOOK
END = os.environ.get("H3_END") == "1"


@torch.no_grad()
def ctx(self, q):
    q = self.ids(q) if isinstance(q, str) else q; k = tuple(q)
    if k not in self.memo:
        e = len(q)
        while e > 2 and not any(c.isalnum() for c in self.m.tokenizer.decode([q[e - 1]])): e -= 1
        n = e - 1; r = [0] + [1 + t * SEG // n for t in range(n)] + [SEG + 1] * (len(q) - e); rt = torch.tensor(r, device=self.dev); z = {}
        self.m.run_with_hooks(torch.tensor([q], device=self.dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(self.nl)])
        z = torch.stack([z[l] for l in range(self.nl)]); v = []
        for j in range(SEG + 2): v.append(z[:, rt == j].mean(1) if j in r else v[-1])
        self.memo[k] = (list(q), rt, torch.stack(v, 1), z[:, 1:].mean(1))
    return self.memo[k]


GRID = 61                                                                # relative positions 0 ... 1; fine enough that equal lengths are copied token by token


@torch.no_grad()
def ctx_token(self, q):
    """as Patch.ctx, but the "groups" are GRID relative positions, each holding the nearest token's activation"""
    q = self.ids(q) if isinstance(q, str) else q; k = tuple(q)
    if k not in self.memo:
        z = {}; self.m.run_with_hooks(torch.tensor([q], device=self.dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(self.nl)])
        z = torch.stack([z[l] for l in range(self.nl)]); n = len(q) - 1; near = lambda t, a, b: int(t * (b - 1) / max(1, a - 1) + .5)
        self.memo[k] = (list(q), torch.tensor([0] + [1 + near(t, n, GRID) for t in range(n)], device=self.dev), z, z[:, 1:].mean(1), torch.tensor([0] + [1 + near(g, GRID, n) for g in range(GRID)], device=self.dev))
    a, r, z, mu, g = self.memo[k]; grid = self.__dict__.setdefault("grid", {})                    # one shared copy per sentence: tests hold thousands of jobs at once
    if k not in grid: grid[k] = z[:, g]
    return a, r, grid[k], mu


MODE = int(os.environ.get("H3_END", 0))
if END: alllayers.Patch.ctx = ctx
if MODE == 2: alllayers.Patch.ctx = ctx_token
if __name__ == "__main__":
    name = sys.argv.pop(1); sys.modules["end_parts"] = sys.modules["__main__"]; print("alignment:", ("five parts", "five parts + final punctuation", "nearest token")[MODE], flush=True); importlib.import_module(name).main()
