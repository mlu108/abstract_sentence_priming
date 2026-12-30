"""Next-token distributions and the diagnostics computed from them (group effects, KL/JS)."""

from typing import Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from structural_priming.data import toks_and_strs


#@torch.no_grad()
def next_token_logprobs(model, tokenizer, text: str, device: Optional[str] = None) -> torch.Tensor:
    """
    Returns log-probs over vocab for the *next* token after `text`.
    Shape: [V]
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    out = model(ids)  # logits: [1, T, V]
    logits_last = out[:, -1, :]        # [1, V]
    return F.log_softmax(logits_last, dim=-1).squeeze(0)  # [V]


def strings_to_single_token_ids(
    items: Iterable[str],
    tokenizer
) -> List[int]:
    """
    Map strings to *single* token ids. Skips any that tokenize to multiple pieces.
    """
    ids = []
    for w in items:
        enc = tokenizer(w, add_special_tokens=False)["input_ids"]
        if len(enc) == 1:
            ids.append(int(enc[0]))
        else:
            # You can log or raise if you prefer strict behavior
            # print(f"[warn] '{w}' is {len(enc)} tokens; skipping.")
            pass
    return sorted(set(ids))


def _priming_delta_PO_from_logp(logp_POctx: torch.Tensor, logp_DOctx: torch.Tensor,
                                do_ids: List[int], po_ids: List[int], eps: float = 1e-12) -> torch.Tensor:
    """
    Δ priming for PO class: Pn(PO | PO′) - Pn(PO | DO′). Inputs must be log-probs [V].
    Returns a scalar tensor with grad.
    """
    def mass(lp, ids): return torch.logsumexp(lp[ids], dim=0).exp()
    P_PO_PO = mass(logp_POctx, po_ids); P_DO_PO = mass(logp_POctx, do_ids)
    P_PO_DO = mass(logp_DOctx, po_ids); P_DO_DO = mass(logp_DOctx, do_ids)
    Pn_PO_PO = P_PO_PO / torch.clamp(P_PO_PO + P_DO_PO, min=eps)
    Pn_PO_DO = P_PO_DO / torch.clamp(P_PO_DO + P_DO_DO, min=eps)
    return (Pn_PO_PO - Pn_PO_DO)


def _logp_nohook(model, tokenizer,device,text: str):
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    logits = model(ids)  # logits: [1, T, V]
    if hasattr(logits, "logits"):
        logits = logits.logits
    logits_last = logits[:, -1, :]        # [1, V]
    return F.log_softmax(logits_last, dim=-1).squeeze(0)  # [V]


def _as_numpy(vec):
    if isinstance(vec, torch.Tensor):
        return vec.detach().cpu().numpy()
    return np.asarray(vec, dtype=float)


def _to_probs_full(vec, eps=1e-12):
    """
    vec: logits or probs over full vocab (1D).
    If it already looks like probs (~[0,1] and sums ~1), clamp and renorm.
    Else treat as logits and softmax stably.
    """
    v = _as_numpy(vec).astype(float)
    s = v.sum()
    if np.all(v >= -eps) and np.all(v <= 1.0 + eps) and abs(s - 1.0) <= 1e-6:
        v = np.clip(v, 0.0, 1.0)
        z = v.sum()
        return v / max(z, eps)
    # logits path
    v = v - np.max(v)
    ex = np.exp(v)
    return ex / max(ex.sum(), eps)


def _renorm_from_indices(logits_or_probs, idx, eps=1e-12):
    """
    Slice probs to a subset of indices and renormalize to a proper distribution.
    """
    p_full = _to_probs_full(logits_or_probs, eps=eps)
    idx = np.asarray(idx, dtype=int)
    if idx.size == 0:
        return np.array([], dtype=float)
    sub = np.clip(p_full[idx], eps, 1.0)  # avoid 0
    z = sub.sum()
    return sub / max(z, eps)


def _kl(p, q, eps=1e-12):
    p = np.clip(_as_numpy(p), eps, 1.0)
    q = np.clip(_as_numpy(q), eps, 1.0)
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _js(p, q, eps=1e-12):
    p = np.clip(_as_numpy(p), eps, 1.0)
    q = np.clip(_as_numpy(q), eps, 1.0)
    m = 0.5 * (p + q)
    return 0.5 * _kl(p, m, eps) + 0.5 * _kl(q, m, eps)


def _js_on_subset(base_logits, pat_logits, subset_idx, eps=1e-12):
    """
    Compute JS divergence between base and patched distributions restricted
    to 'subset_idx' and renormalized on that subset.
    """
    p = _renorm_from_indices(base_logits, subset_idx, eps=eps)
    q = _renorm_from_indices(pat_logits,  subset_idx, eps=eps)
    if p.size == 0 or q.size == 0:
        return np.nan
    return _js(p, q, eps=eps)


def _topk_by_base_prob_other(logp_base: torch.Tensor, adp_ids: List[int], det_ids: List[int], k: int) -> np.ndarray:
    p = _to_probs_np(logp_base)
    V = p.shape[0]
    others = _other_ids(V, adp_ids, det_ids)
    if k <= 0 or k >= len(others):
        return others
    idx = others[np.argsort(p[others])[::-1][:k]]
    return idx


def _to_probs_np(logp: torch.Tensor) -> np.ndarray:
    return logp.detach().exp().cpu().numpy()


def _other_ids(V: int, adp_ids: List[int], det_ids: List[int]) -> np.ndarray:
    mask = np.ones(V, dtype=bool)
    mask[np.array(adp_ids, dtype=int)] = False
    mask[np.array(det_ids, dtype=int)] = False
    return np.nonzero(mask)[0]


def _in_context_non_adp_det_ids(tokenizer, text: str, adp_ids: List[int], det_ids: List[int]) -> np.ndarray:
    ids, _ = toks_and_strs(tokenizer, text)
    ids = ids.squeeze(0).tolist()
    ban = set(int(i) for i in (adp_ids + det_ids))
    return np.array(sorted({int(i) for i in ids if int(i) not in ban}), dtype=int)


def in_context_non_syntax_ids(tokenizer, text: str, adp_ids, det_ids) -> np.ndarray:
    """Token ids that appear in `text`, minus the given category ids."""
    ids, _ = toks_and_strs(tokenizer, text)
    ids = ids.squeeze(0).tolist()
    banned = set(int(x) for x in np.concatenate([np.asarray(list(adp_ids)).reshape(-1), np.asarray(list(det_ids)).reshape(-1)]))
    return np.array(sorted({int(i) for i in ids if int(i) not in banned}), dtype=int)
