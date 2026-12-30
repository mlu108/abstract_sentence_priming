"""Use the trained subspaces ("probes") directly.   python probe.py   runs a small demo (CPU is enough).

    from probe import load_model, load_probe, coordinates, next_words, logprob
    model = load_model()                       # GPT-2 small in TransformerLens
    U = load_probe("joint")                    # or "perlayer"; [12 layers, 768, 64], orthonormal columns

    coordinates(model, U, "The bird is hurt by the boy.")                       # the sentence inside the subspace: [12, tokens, 64]
    logprob(model, " The fly is killed by the swatter.", context=A, donor=B, U=U)      # log P(next sentence) after A, with B's values inside the subspace

A layer's subspace is read and written at the residual stream BEFORE the layer (blocks.{l}.hook_resid_pre), at every token except the first.
Context and donor need the same number of tokens: token t of the context gets the values of token t of the donor.
Use TransformerLens with its default weight processing, as load_model() does: the probes were trained on that residual stream, not on the one of the Hugging Face model."""
from pathlib import Path
import torch
PROBES = Path(__file__).resolve().parent / "probes"
NAMES = {"joint": "joint_r64_l0.5", "perlayer": "perlayer_r64_l3"}
HOOK = "blocks.{}.hook_resid_pre".format


def load_probe(name="joint", seed=42, folder=PROBES):
    """name: "joint", "perlayer" or a folder in probes/ (e.g. "perlayer_r64_l10"); seed 42 is the one of the reports, 43 and 44 exist for the two main models"""
    f = Path(folder) / NAMES.get(name, name) / f"seed{seed}"; ld = lambda p: torch.load(p, map_location="cpu")["U"]["natural"].float()
    return ld(f / "joint.pt") if (f / "joint.pt").exists() else torch.stack([ld(f / f"layer{l}.pt") for l in range(12)])


def load_model(device=None):
    from transformer_lens import HookedTransformer
    m = HookedTransformer.from_pretrained("gpt2-small", device=device or ("cuda" if torch.cuda.is_available() else "cpu")).eval(); [p.requires_grad_(False) for p in m.parameters()]; return m


def ids(model, text): return model.tokenizer(text, add_special_tokens=False)["input_ids"] if isinstance(text, str) else list(text)        # no start-of-text token, as in training


@torch.no_grad()
def activations(model, text):
    """[12, tokens, 768]"""
    z = {}; model.run_with_hooks(torch.tensor([ids(model, text)], device=model.cfg.device), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(12)])
    return torch.stack([z[l] for l in range(12)])


def coordinates(model, U, text): return torch.einsum("ltd,ldk->ltk", activations(model, text), U.to(model.cfg.device))


def swap_hooks(model, context, donor, U, layers=range(12)):
    """hooks for model.run_with_hooks(tokens of context + anything). U=None swaps the whole representation"""
    n = len(ids(model, context)); assert n == len(ids(model, donor)), f"context has {n} tokens, donor {len(ids(model, donor))}: they must be equal"; V = activations(model, donor)
    def f(l):
        u = None if U is None else U[l].to(model.cfg.device)
        def hook_fn(h, hook): h = h.clone(); d = V[l, 1:] - h[:, 1:n]; h[:, 1:n] += d if u is None else d @ u @ u.T; return h
        return hook_fn
    return [(HOOK(l), f(l)) for l in layers]


@torch.no_grad()
def logits(model, context, following="", donor=None, U=None, layers=range(12)):
    q = ids(model, context) + (ids(model, following) if following else [])
    return model.run_with_hooks(torch.tensor([q], device=model.cfg.device), return_type="logits", fwd_hooks=[] if donor is None else swap_hooks(model, context, donor, U, layers))[0].float()


def logprob(model, following, context, donor=None, U=None, layers=range(12)):
    """log P(following | context); `following` starts with a space"""
    y = ids(model, following); p = torch.log_softmax(logits(model, context, following, donor, U, layers), -1); s = len(ids(model, context)) - 1
    return float(p[torch.arange(s, s + len(y)), torch.tensor(y, device=p.device)].sum())


def next_words(model, context, following="", donor=None, U=None, k=8, layers=range(12)):
    p = torch.softmax(logits(model, context, following, donor, U, layers)[-1], -1).topk(k); return [(model.tokenizer.decode([int(i)]), round(float(v), 3)) for v, i in zip(*p)]


if __name__ == "__main__":
    import math
    m = load_model(); A, B = "The monk gives the very old sailor a hat.", "The clown shows a small cake to the teacher."                       # DO and PO primes with the same number of tokens
    DO, PO = " The doctor hands the boxer an apple.", " The doctor hands an apple to the boxer."
    def p_po(ctx, **k): d = logprob(m, PO, ctx, **k) - logprob(m, DO, ctx, **k); return 1 / (1 + math.exp(-d))
    print(f"tokens: {len(ids(m, A))} and {len(ids(m, B))}\nP(PO instead of DO as the next sentence)\n  after the DO prime  {A!r}: {p_po(A):.3f}\n  after the PO prime  {B!r}: {p_po(B):.3f}\n  after the DO prime, with the values of the PO prime inside ...")
    for n in ("joint", "perlayer"): U = load_probe(n); print(f"    the {n} subspace: {p_po(A, donor=B, U=U):.3f}")
    r = [p_po(A, donor=B, U=torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0]) for g in range(21, 26)]; print(f"    5 random subspaces: {sum(r) / 5:.3f} ({min(r):.3f} to {max(r):.3f})\n    the whole representation: {p_po(A, donor=B, U=None):.3f}")
    print("One example only. The averages over all items are in the reports.")
