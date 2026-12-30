"""Stimulus loading, train/val/test splitting, and prime+target prompt construction (DO/PO)."""

import csv
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


def _split_ids(ids: List[str], train=0.7, val=0.15, seed=42):
    rng = random.Random(seed); ids = ids[:]
    rng.shuffle(ids)
    n = len(ids); n_train = int(train*n); n_val = int(val*n)
    return ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]


def _norm_headers(fieldnames): return [h.strip() for h in (fieldnames or [])]


def load_pairs_auto(path: str) -> Dict[str, Dict[str,str]]:
    """
    Supports either format:
      (A) id,do_po,sentence
      (B) id,DO,PO
    Returns: { id: {"DO": "...", "PO": "..."} }
    """
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f); headers = _norm_headers(next(r, []))
    low = {h.lower() for h in headers}

    if {"id","do_po","sentence"}.issubset(low):
        pairs = {}
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            m = {h.lower(): h for h in _norm_headers(rd.fieldnames)}
            for row in rd:
                _id  = str(row[m["id"]]).strip()
                kind = str(row[m["do_po"]]).strip().upper()
                sent = str(row[m["sentence"]]).strip()
                pairs.setdefault(_id, {})[kind] = sent
        return {i:d for i,d in pairs.items() if "DO" in d and "PO" in d}

    if {"id","do","po"}.issubset(low):
        pairs = {}
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            m = {h.lower(): h for h in _norm_headers(rd.fieldnames)}
            for row in rd:
                _id = str(row[m["id"]]).strip()
                pairs[_id] = {"DO": str(row[m["do"]]).strip(),
                              "PO": str(row[m["po"]]).strip()}
        return pairs

    raise ValueError(f"Unrecognized CSV headers in {path}: {headers}")


def toks_and_strs(tokenizer, text: str):
    enc = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"]          # [1, T]
    toks = [tokenizer.decode([i]) for i in ids[0].tolist()]
    return ids, toks


def token_common_prefix(tokenizer, s1: str, s2: str) -> str:
    """Token-level common prefix; returns a string (concatenated token decodes)."""
    ids1 = tokenizer(s1, add_special_tokens=False)["input_ids"]
    ids2 = tokenizer(s2, add_special_tokens=False)["input_ids"]
    L = min(len(ids1), len(ids2))
    common = []
    for i in range(L):
        if ids1[i] != ids2[i]: break
        common.append(ids1[i])
    return "".join(tokenizer.decode([t]) for t in common)


# Match determiners either at start (^) or after whitespace (\s)
# We capture two groups: (prefix_space_or_start, core_determiner)
_DET_PATTERN = re.compile(r'(^|\s)(a|an|the|this|that)\b', flags=re.IGNORECASE)


# For eligibility checks, compare the lowercased core (no leading space)
_SELECTED_CORES_DEFAULT = {"a", "the", "this", "that"}  # (no "an" unless you add it)


def _find_determiners(text: str) -> List[Tuple[int, int, str, str]]:
    """
    Return list of (start, end, matched_with_original_prefix, core_lower)
    - matched_with_original_prefix preserves original casing and whether it had a leading space.
    - core_lower is the lowercased core word (a/the/this/that/an) with no leading space.
    """
    spans = []
    for m in _DET_PATTERN.finditer(text):
        # Prefix ("" if at start-of-string, " " if after space)
        prefix = m.group(1)
        # Core determiner span (original casing)
        core_start = m.start(2)
        core_end   = m.end(2)
        core_orig  = text[core_start:core_end]
        matched_with_prefix = (prefix + core_orig)
        spans.append((m.start(), m.end(), matched_with_prefix, core_orig.lower()))
    return spans


def _match_casing(template_with_prefix: str, replacement_with_leading_space: str) -> str:
    """
    Adjust `replacement_with_leading_space` to match the casing pattern of `template_with_prefix`.
    Preserves presence/absence of leading space from the template.
    """
    has_leading_space = template_with_prefix[:1].isspace()
    # Extract the template's core text (strip off any leading space)
    template_core = template_with_prefix.lstrip()
    # Get replacement "core" (strip off leading space from the provided replacement token)
    repl_core = replacement_with_leading_space.lstrip()

    if template_core.isupper():
        repl_core = repl_core.upper()
    elif template_core.istitle():
        repl_core = repl_core.capitalize()
    else:
        repl_core = repl_core.lower()

    return ((" " if has_leading_space else "") + repl_core)


def _apply_replacements(text: str, replacements: Dict[int, str],
                        spans: List[Tuple[int, int, str, str]]) -> str:
    """Safely apply replacements (index -> new_token) to text."""
    if not replacements:
        return text
    out, cursor = [], 0
    for idx, (start, end, old_with_prefix, core_lower) in enumerate(spans):
        if idx in replacements:
            out.append(text[cursor:start])
            out.append(replacements[idx])
            cursor = end
    out.append(text[cursor:])
    return "".join(out)


def load_pairs_and_diverse_do_and_targets(path, diversify: bool = True, *,
                                          selected_det_words=None, verbose: bool = False,
                                          seed: Optional[int] = 42) -> Dict[str, dict]:
    """
    Load DO/PO sentence pairs and optionally diversify determiners across both.

    Diversification (paired across sentences):
      Pair 1: DO_DET1 & PO_DET1  → choice1  (always replaced if exist)
      Pair 2: DO_DET2 & PO_DET3  → choice2  (replace only if BOTH ∈ selected_det_words)
      Pair 3: DO_DET3 & PO_DET2  → choice3  (replace only if BOTH ∈ selected_det_words)
      DO_target_token := resulting DO_DET2 (== resulting PO_DET3)
    """
    # selected_det_words can still be [" a"," the"," this"," that"]; we also derive the core set.
    if selected_det_words is None:
        selected_det_words = [" a", " the", " this", " that"]
    selected_core_set = {w.strip().lower() for w in selected_det_words} or set(_SELECTED_CORES_DEFAULT)

    if seed is not None:
        random.seed(seed)

    def _norm_headers(hs):
        return [h.strip().lower() for h in hs]

    pairs = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = _norm_headers(reader.fieldnames)
        low = set(headers)
        m = {h.lower(): h for h in reader.fieldnames}

        if {"id", "do_po", "sentence"}.issubset(low):
            tmp = {}
            for row in reader:
                _id  = str(row[m["id"]]).strip()
                kind = str(row[m["do_po"]]).strip().upper()
                sent = str(row[m["sentence"]]).strip()
                tmp.setdefault(_id, {})[kind] = sent
            pairs = {i: d for i, d in tmp.items() if "DO" in d and "PO" in d}

        elif {"id", "do", "po"}.issubset(low):
            for row in reader:
                _id = str(row[m["id"]]).strip()
                pairs[_id] = {"DO": str(row[m["do"]]).strip(),
                              "PO": str(row[m["po"]]).strip()}
        else:
            raise ValueError(f"Unrecognized CSV headers in {path}: {reader.fieldnames}")

    diversified = {}
    for pid, pair in pairs.items():
        do_sent = pair["DO"]
        po_sent = pair["PO"]
        po_target = " to"

        if not diversify:
            diversified[pid] = {
                "DO": do_sent,
                "DO_target_token": " a",
                "PO": po_sent,
                "PO_target_token": po_target,
            }
            if verbose and " a" not in do_sent:
                print(f"[warn] (no-diversify) pid={pid}: no literal ' a' found in DO (kept original).")
            continue

        # Find determiners (now includes sentence-initial determiners)
        do_spans = _find_determiners(do_sent)   # [(start,end, old_with_prefix, core_lower), ...]
        po_spans = _find_determiners(po_sent)

        if len(do_spans) < 3 or len(po_spans) < 3:
            if verbose:
                print(f"[warn] pid={pid}: found DO={len(do_spans)} dets, PO={len(po_spans)} dets; expected ≥3 in each.")

        # Random choices (with leading space; casing will be aligned later)
        choice1 = " " + random.choice([w.strip() for w in selected_det_words])
        choice2 = " " + random.choice([w.strip() for w in selected_det_words])
        choice3 = " " + random.choice([w.strip() for w in selected_det_words])

        def _cur(span_list, idx):
            """Return (old_with_prefix, core_lower) at index, or (None, None)."""
            return span_list[idx][2], span_list[idx][3] if 0 <= idx < len(span_list) else (None, None)

        # Read current tokens/cores
        do1, do1_core = _cur(do_spans, 0)
        do2, do2_core = _cur(do_spans, 1)
        do3, do3_core = _cur(do_spans, 2)
        po1, po1_core = _cur(po_spans, 0)
        po2, po2_core = _cur(po_spans, 1)
        po3, po3_core = _cur(po_spans, 2)

        do_repl, po_repl = {}, {}

        # Pair 1: always replace if exist
        if do1 is not None:
            do_repl[0] = _match_casing(do1, choice1)
        if po1 is not None:
            po_repl[0] = _match_casing(po1, choice1)

        # Pair 2: DO_DET2 & PO_DET3 conditional on BOTH cores in selected_core_set
        cond_pair2 = (do2_core in selected_core_set) and (po3_core in selected_core_set)
        if cond_pair2:
            if do2 is not None:
                do_repl[1] = _match_casing(do2, choice2)
            if po3 is not None:
                po_repl[2] = _match_casing(po3, choice2)

        # Pair 3: DO_DET3 & PO_DET2 conditional on BOTH cores in selected_core_set
        cond_pair3 = (do3_core in selected_core_set) and (po2_core in selected_core_set)
        if cond_pair3:
            if do3 is not None:
                do_repl[2] = _match_casing(do3, choice3)
            if po2 is not None:
                po_repl[1] = _match_casing(po2, choice3)

        # Apply replacements
        new_do_sent = _apply_replacements(do_sent, do_repl, do_spans)
        new_po_sent = _apply_replacements(po_sent, po_repl, po_spans)

        # Set DO_target_token := resulting DO_DET2
        resulting_do_spans = _find_determiners(new_do_sent)
        if len(resulting_do_spans) >= 2:
            do_target_token = resulting_do_spans[1][2]  # includes correct prefix (space or none) & casing
        else:
            # fallback
            if 1 in do_repl:
                do_target_token = do_repl[1]
            elif do2 is not None:
                do_target_token = do2
            else:
                do_target_token = " a"
            if verbose:
                print(f"[warn] pid={pid}: could not reliably set DO_target_token; using '{do_target_token}'.")

        if verbose:
            def _fmt(spans): return [s for (_, _, s, _) in spans[:3]]
            print(f"[info] pid={pid}:"
                  f"\n  DO before: {_fmt(do_spans)}"
                  f"\n  PO before: {_fmt(po_spans)}"
                  f"\n  choices: ch1={choice1}, ch2={choice2}, ch3={choice3}, cond2={cond_pair2}, cond3={cond_pair3}"
                  f"\n  DO after:  {_fmt(_find_determiners(new_do_sent))}"
                  f"\n  PO after:  {_fmt(_find_determiners(new_po_sent))}"
                  f"\n  DO_target_token := {do_target_token}")

        diversified[pid] = {
            "DO": new_do_sent,
            "DO_target_token": do_target_token,
            "PO": new_po_sent,
            "PO_target_token": po_target,
        }

    return diversified


def ensure_period_space(s: str) -> str:
    s = s.rstrip()
    if not s.endswith("."): s += "."
    return s + " "


def _tok_len(tokenizer, text: str) -> int:
    ids, _ = toks_and_strs(tokenizer, text)
    return int(ids.numel())


def _bucket_by_len(tokenizer, strings):
    buckets = defaultdict(list)
    for s in strings:
        L = _tok_len(tokenizer, s)
        buckets[L].append(s)
    return buckets


def _pick_other_same_len_bucketed(buckets, avoid, target_len):
    #print(target_len,buckets)
    cand = [s for s in buckets.get(target_len, []) if s and s != avoid]
    return random.choice(cand) if cand else None


# ---- helpers you’ll need once ----
def _build_DO_PO_ctx_and_targets(tokenizer, target_pair: dict, context_pair: dict):
    """
    Build DO′ and PO′ with the common prefix and return the per-example target tokens
    coming from the (diversified) context rows.
    Expects context_pair to have "DO_target_token" and "PO_target_token" (from your loader).
    """
    prefix = token_common_prefix(tokenizer, target_pair["DO"], target_pair["PO"])
    DO_ctx = ensure_period_space(context_pair["DO"]) + prefix
    PO_ctx = ensure_period_space(context_pair["PO"]) + prefix
    DO_tok = context_pair.get("DO_target_token", None)
    PO_tok = context_pair.get("PO_target_token", None)
    return DO_ctx, PO_ctx, DO_tok, PO_tok
