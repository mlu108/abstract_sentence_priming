"""Residual-stream caching and interchange hooks (subspace-restricted DII and whole-residual swaps)."""

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def cache_resid_pre(model, toks) -> Dict[int, torch.Tensor]:
    """Returns {layer: resid_pre[1, T, d]} for all layers."""
    with torch.no_grad():
        logits, cache = model.run_with_cache(toks, return_type="logits")
    n_layers = model.cfg.n_layers
    return {l: cache[f"blocks.{l}.hook_resid_pre"] for l in range(n_layers)}


def _safe_cache_or_none(cache_fn, text: Optional[str]):
    if text is None:
        return None
    return cache_fn(text)


def _first_sentence_token_len(tokenizer, text: str) -> int:
    """# tokens up to and including the first '.' ; if none, whole string."""
    if not isinstance(text, str):
        return 0
    idx = text.find(".")
    sub = text if idx == -1 else text[: idx + 1]  # include the period
    ids = tokenizer(sub, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return int(ids.shape[1])


def _dii_swap_hook_from_tensor(src_resid_tensor: torch.Tensor, U_provider, layer: int, T_patch: Optional[int] = None):
    """DII hook: dest <- dest + P_U(src - dest), only over the first T_patch positions
    (or min(len(dest), len(src)) if T_patch is None)."""
    act_name = f"blocks.{layer}.hook_resid_pre"
    src_resid_tensor = src_resid_tensor.detach()

    def hook_fn(dest, hook):
        U = U_provider().to(dest.device, dtype=dest.dtype)  # [d,k]
        PU = U @ U.T
        T_max = min(dest.shape[1], src_resid_tensor.shape[1])
        T = min(T_patch, T_max) if (T_patch is not None) else T_max
        if T <= 0:
            return dest
        base = dest[:, :T, :]
        srcT = src_resid_tensor[:, :T, :].to(dest.device, dest.dtype)
        dest[:, :T, :] = base + torch.einsum("ij,btj->bti", PU, (srcT - base))
        return dest

    return (act_name, hook_fn)


def _whole_swap_hook_from_tensor_firstsent(src_resid_tensor: torch.Tensor, layer: int, T_patch: Optional[int] = None):
    """Hook that fully replaces dest with src (whole-representation patching), over the first T_patch positions."""
    act_name = f"blocks.{layer}.hook_resid_pre"
    src_resid_tensor = src_resid_tensor.detach()

    def hook_fn(dest, hook):
        T_src, T_dest = src_resid_tensor.shape[1], dest.shape[1]
        T = min(T_dest, T_src, T_patch if T_patch is not None else max(T_dest, T_src))
        if T > 0:
            dest[:, :T, :] = src_resid_tensor[:, :T, :].to(dest.device, dest.dtype)
        return dest

    return (act_name, hook_fn)


def _lp_patched_subspace_firstsent(model, tokenizer, device, layers, U_by_layer, dest_text: str, src_cache_obj: dict):
    """Apply subspace DII at all `layers` simultaneously, restricted to the shorter of the
    destination's/source's first-sentence token span."""
    base_ids = tokenizer(dest_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    T_dest_first = _first_sentence_token_len(tokenizer, dest_text)
    T_src_first = src_cache_obj["T_first"]
    T_patch = min(T_dest_first, T_src_first)

    hooks = []
    for L in layers:
        src_resid_tensor = src_cache_obj["resid_by_layer"][L]
        U_tensor = U_by_layer[L]
        def _provider(U=U_tensor):
            return U
        hooks.append(_dii_swap_hook_from_tensor(src_resid_tensor, _provider, L, T_patch=T_patch))

    logits = model.run_with_hooks(base_ids, fwd_hooks=hooks, return_type="logits")
    if hasattr(logits, "logits"):
        logits = logits.logits
    return F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)


def _lp_patched_whole_firstsent(model, tokenizer, device, layers, dest_text: str, src_cache_obj: dict):
    """Whole-representation DII at all `layers`, restricted to first-sentence token positions."""
    base_ids = tokenizer(dest_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    T_dest_first = _first_sentence_token_len(tokenizer, dest_text)
    T_src_first = src_cache_obj["T_first"]
    T_patch = min(T_dest_first, T_src_first)

    hooks = []
    for L in layers:
        src_resid_tensor = src_cache_obj["resid_by_layer"][L]
        hooks.append(_whole_swap_hook_from_tensor_firstsent(src_resid_tensor, L, T_patch=T_patch))

    logits = model.run_with_hooks(base_ids, fwd_hooks=hooks, return_type="logits")
    if hasattr(logits, "logits"):
        logits = logits.logits
    return F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
