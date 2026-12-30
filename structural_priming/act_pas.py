"""ACT/PAS (voice alternation) counterparts of the DO/PO data, prompt and evaluation code.

Secondary to the DO/PO pipeline: carried over unchanged, not yet unified with it."""

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from tqdm import tqdm

from structural_priming.data import (
    _bucket_by_len,
    _pick_other_same_len_bucketed,
    _split_ids,
    _tok_len,
    ensure_period_space,
    token_common_prefix,
    toks_and_strs,
)
from structural_priming.interventions import (
    _first_sentence_token_len,
    _lp_patched_subspace_firstsent,
    _lp_patched_whole_firstsent,
    _safe_cache_or_none,
    cache_resid_pre,
)
from structural_priming.metrics import (
    _js_on_subset,
    _logp_nohook,
    _other_ids,
    _topk_by_base_prob_other,
    in_context_non_syntax_ids,
)
from structural_priming.plotting import _annotate_p, _get, js_pvalue, js_samples_from_rows, plot_js_panels


def load_act_pas(path: str, *, normalize_legacy: bool = True, dedup_policy: str = "last") -> Dict[str, Dict[str, str]]:
    """CSV headers (case-insensitive): ['id', 'act_pas', 'sentence']. Returns {id: {"ACT": sent, "PAS": sent}}."""
    label_map = {"ACT": "ACT", "PAS": "PAS"}
    if normalize_legacy:
        label_map.update({"PO": "ACT", "DO": "PAS"})

    tmp: Dict[str, Dict[str, str]] = {}
    with open(str(Path(path)), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = [h.strip() for h in (reader.fieldnames or [])]
        expected = {"id", "act_pas", "sentence"}
        if not expected.issubset({h.lower() for h in headers}):
            raise ValueError(f"Expected headers >= {sorted(expected)}, got {headers}")
        lk = {h.lower(): h for h in headers}

        for row in reader:
            rid = str(row.get(lk.get("id", "id"), "")).strip()
            lab = str(row.get(lk.get("act_pas", "act_pas"), "")).strip().upper()
            sent = str(row.get(lk.get("sentence", "sentence"), "")).strip()
            if not rid or not lab or not sent:
                continue
            if lab not in label_map:
                continue
            lab = label_map[lab]
            bucket = tmp.setdefault(rid, {})
            if lab in bucket and dedup_policy == "last":
                bucket[lab] = sent
            elif lab not in bucket:
                bucket[lab] = sent

    pairs = {rid: d for rid, d in tmp.items() if "ACT" in d and "PAS" in d}
    if not pairs:
        raise RuntimeError(f"No (ACT & PAS) pairs found in {path}.")
    return pairs


def _first_sentence_text_actpas(text: str) -> str:
    parts = re.split(r'(?<=[.!?])\s+', text.strip(), maxsplit=1)
    return parts[0] if parts else text.strip()


def _first_clause_text_actpas(text: str) -> str:
    """From the first sentence, take the first clause (split on , ; : -- em dash)."""
    sent0 = _first_sentence_text_actpas(text)
    return re.split(r'\s*[,:;—-]\s*', sent0, maxsplit=1)[0].strip()


def _load_spacy_english_actpas():
    try:
        import spacy
        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
    except Exception:
        return None


_SPACY_NLP_ACTPAS = _load_spacy_english_actpas()


_AUX_ACTPAS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
}


def _pick_first_verb_token_string(text: str, tokenizer, *, verbose: bool = False) -> str:
    """String (with leading space) for the FIRST VERB/AUX in the FIRST CLAUSE. Uses spaCy POS
    if available, else a suffix/aux-list heuristic. A file given with --verb-annotations overrides both."""
    from structural_priming import verbs
    saved = verbs.first_verb(text)
    if saved is not None:
        return saved
    clause0 = _first_clause_text_actpas(text)

    if _SPACY_NLP_ACTPAS is not None:
        try:
            doc = _SPACY_NLP_ACTPAS(clause0)
            candidates = [t for t in doc if t.pos_ in {"VERB", "AUX"}]
            if candidates:
                w = candidates[0].text
                return (" " + w) if not w.startswith(" ") else w
        except Exception:
            pass

    tokens = [w for w in clause0.strip().split() if w]
    for w in tokens:
        w_clean = w.strip(",'\"“”()[]{}:;")
        lc = w_clean.lower()
        if lc in _AUX_ACTPAS or lc.endswith("ed") or lc.endswith("ing") or lc.endswith("s"):
            return " " + w_clean
    return " " + (tokens[0] if tokens else "")


def _first_token_of_word(word_like: str, tokenizer) -> str:
    """The first token of a word (with its leading space): the token a model has to produce
    first to repeat that word. For a one-token word it is the word itself; for " chases"
    (" ch" + "ases") it is " ch". (This used to take the LAST token, "ases", which never follows
    a subject directly.)"""
    s = word_like if (word_like and word_like[0] == " ") else (" " + (word_like or ""))
    ids = tokenizer.encode(s, add_special_tokens=False)
    return tokenizer.decode([ids[0]]) if ids else s


def _build_ACT_PAS_ctx_and_targets(tokenizer, target_pair: dict, context_pair: dict, *, verbose: bool = False):
    """Build ACT'/PAS' using the common prefix from the target pair. INCONTEXT tokens: the
    FIRST VERB/AUX in the FIRST CLAUSE of the *context* row, unless ACT_target_token /
    PAS_target_token are explicitly provided. Training (syntax_abstract_train_probe_DAS_all_layers_ACT_PAS.py)
    calls this same function, so it sees exactly the contexts and INCONTEXT tokens evaluation uses."""
    prefix = token_common_prefix(tokenizer, target_pair["ACT"], target_pair["PAS"])
    ACT_ctx = ensure_period_space(context_pair["ACT"]) + prefix
    PAS_ctx = ensure_period_space(context_pair["PAS"]) + prefix

    act_tok = context_pair.get("ACT_target_token", None)
    pas_tok = context_pair.get("PAS_target_token", None)

    if not act_tok:
        act_word = _pick_first_verb_token_string(context_pair["ACT"], tokenizer, verbose=verbose)
        act_tok = _first_token_of_word(act_word, tokenizer)
    if not pas_tok:
        pas_word = _pick_first_verb_token_string(context_pair["PAS"], tokenizer, verbose=verbose)
        pas_tok = _first_token_of_word(pas_word, tokenizer)

    return ACT_ctx, PAS_ctx, act_tok, pas_tok


def _iter_csv_rows_actpas(csv_path: str):
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lk = {h.lower(): h for h in (reader.fieldnames or [])}
        for row in reader:
            rid = str(row.get(lk.get("id", "id"), "")).strip()
            lab = str(row.get(lk.get("act_pas", "act_pas"), "")).strip().upper()
            sent = str(row.get(lk.get("sentence", "sentence"), "")).strip()
            if not rid or not lab or not sent:
                continue
            if lab == "PO":
                lab = "ACT"
            if lab == "DO":
                lab = "PAS"
            yield rid, lab, sent


def _load_spacy_en_for_pos_actpas():
    try:
        import spacy
        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
    except Exception:
        return None


_SPACY_POS_ACTPAS = _load_spacy_en_for_pos_actpas()


def spacy_tagger_available() -> bool:
    """Whether spaCy's English tagger (en_core_web_sm) loaded. Without it the two verb finders above
    fall back to rules that give different word sets: `build_all_act_words_from_csv` keeps every
    non-auxiliary single-token word of the ACT sentences (nouns and "The" included), and
    `_pick_first_verb_token_string` takes the first word ending in -s/-ed/-ing, which is the subject
    for sentences like "The skiers are ..."."""
    return _SPACY_POS_ACTPAS is not None and "tagger" in _SPACY_POS_ACTPAS.pipe_names


def warn_if_no_spacy_tagger() -> bool:
    """Say so on stderr when the fallback is in use; returns `spacy_tagger_available()` for the run record."""
    ok = spacy_tagger_available()
    if not ok:
        import sys
        print("[warning] spaCy's en_core_web_sm tagger is not available, so ACT/PAS verbs are found by the "
              "fallback rules: the 'all ACT words' set then includes nouns and function words, and the "
              "in-context verb is wrong for some sentences. Numbers differ from a run with the tagger. "
              "Install it with:  python -m spacy download en_core_web_sm", file=sys.stderr)
    return ok


def _looks_like_main_verb_heuristic_actpas(w: str) -> bool:
    wl = w.lower().strip(",'\"“”()[]{}:;")
    if wl in _AUX_ACTPAS:
        return False
    return wl.endswith(("ed", "ing", "s")) or True  # permissive fallback


def _extract_surface_main_verbs_actpas(text: str):
    from structural_priming import verbs
    saved = verbs.main_verbs(text)          # a file given with --verb-annotations overrides spaCy and the rules
    if saved is not None:
        yield from saved
        return
    if _SPACY_POS_ACTPAS is not None and "tagger" in _SPACY_POS_ACTPAS.pipe_names:
        try:
            doc = _SPACY_POS_ACTPAS(text)
            for tok in doc:
                if tok.pos_ == "VERB":
                    yield tok.text
            return
        except Exception:
            pass
    for w in text.split():
        if _looks_like_main_verb_heuristic_actpas(w):
            yield w.strip(",'\"“”()[]{}:;")


def _single_tokenizeable_with_space(s: str, tokenizer) -> bool:
    ss = s if s.startswith(" ") else " " + s
    return len(tokenizer.encode(ss, add_special_tokens=False)) == 1


def build_all_act_words_from_csv(data_csv: str, tokenizer, min_freq: int = 1, top_n: Optional[int] = None, verbose: bool = False) -> List[str]:
    """Corpus-derived, single-token ACT main verbs from `data_csv`'s ACT rows -- the ACT_PAS_ALL
    open-class word set. Matches build_all_act_words_from_csv in
    syntax_abstract_train_probe_DAS_all_layers_ACT_PAS.py, called there on the *target* CSV."""
    counts = Counter()
    for _, lab, sent in _iter_csv_rows_actpas(data_csv):
        if lab == "ACT":
            for v in _extract_surface_main_verbs_actpas(sent):
                counts[v] += 1
    items = [(w, n) for w, n in counts.items() if n >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if top_n is not None:
        items = items[:top_n]

    out, seen = [], set()
    for w, _ in items:
        s = w if w.startswith(" ") else " " + w
        if _single_tokenizeable_with_space(w, tokenizer) and s not in seen:
            seen.add(s)
            out.append(s)
    if verbose:
        print(f"[ACT verbs] kept {len(out)} single-token verbs (min_freq={min_freq}, top_n={top_n})")
    return out


def evaluate_patching_subspace_different_conditions_ACT_PAS(
    model, tokenizer,
    target_csv: str, context_csv: str,
    layers: List[int],
    U_by_layer: Optional[Dict[int, torch.Tensor]],
    *,
    patch_mode: str = "subspace",          # "subspace" | "whole"
    split: str = "test",                   # "train" | "val" | "test" | "all"
    seed: int = 42,
    device: Optional[str] = None,
    out_dir: str = "subspace_patching_eval",
    tag: str = "subspace_patch_allpos",
    topk_k: int = 50,
    need_within_construction_patching: bool = True,
    lang: str = "en",
    group_tokens: str = "single",
):
    """ACT<->PAS activation patching restricted to the first-sentence token positions, either
    through a learned DAS subspace (`patch_mode="subspace"`, using `U_by_layer`) or as a full
    whole-residual replacement (`patch_mode="whole"`). ACT/PAS analog of
    evaluate_patching_subspace_different_conditions, ported from
    syntax_abstract_train_probe_DAS_EVALUATE_act_pas.ipynb
    (evaluate_patching_subspace_different_conditions_ACT_PAS). Computes, for both ACT->PAS and
    PAS->ACT, the same four conditions (baseline, matched, unmatched, within_const/
    within_construction) over four groups instead of DO/PO's determiner/adposition classes:
      - INCONTEXT          : the per-row first VERB/AUX of the context sentence (see
                              _build_ACT_PAS_ctx_and_targets).
      - ACT_PAS_COMPAT      : construction-compatible: transitive verbs vs forms of "be" (Dactpas).
      - ACT_PAS_OOC         : out-of-context: intransitive verbs vs the other auxiliaries, with
                              each row's own INCONTEXT verb/aux excluded (Dpos).
    The groups are defined in structural_priming/act_pas_groups.py; `lang` picks the language's
    groups and `group_tokens` how words become tokens (act_pas_groups.group_ids). The split is by
    item id, and id i is the same item in every language, so a probe trained on one language's
    train ids is tested here on the other language's translations of its test ids.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    assert patch_mode in ("subspace", "whole")
    if patch_mode == "subspace":
        assert U_by_layer is not None, "U_by_layer is required when patch_mode='subspace'"

    # --- data: independent target/context pools + splits, mirroring the DO/PO evaluator and
    # the ACT/PAS training script's own target_csv/context_csv split (rather than the
    # notebook's single-data_csv shortcut). ---
    targets = load_act_pas(target_csv)
    contexts = load_act_pas(context_csv)
    tid_train, tid_val, tid_test = _split_ids(list(targets.keys()), seed=seed)
    cid_train, cid_val, cid_test = _split_ids(list(contexts.keys()), seed=seed)
    split_map = {
        "train": (tid_train, cid_train), "val": (tid_val, cid_val),
        "test": (tid_test, cid_test), "all": (list(targets.keys()), list(contexts.keys())),
    }
    tids, cids = split_map[split]

    # --- word groups: structural_priming/act_pas_groups.py, the same ones training uses ---
    from structural_priming.act_pas_groups import as_array, group_ids
    groups = group_ids(tokenizer, verbose=True, lang=lang, token_mode=group_tokens)
    act_ids_compat, pas_ids_compat = as_array(groups["act_compat"]), as_array(groups["pas_compat"])
    act_ids_ooc, pas_ids_ooc = as_array(groups["act_ooc"]), as_array(groups["pas_ooc"])
    # Every grouped token, for the "rest of the vocabulary" measures (JS, top-k) below.
    act_ids_all = as_array([*act_ids_compat, *act_ids_ooc])
    pas_ids_all = as_array([*pas_ids_compat, *pas_ids_ooc])

    def _to_probs(vec):
        v = vec.detach().cpu().numpy() if isinstance(vec, torch.Tensor) else np.asarray(vec)
        if v.ndim != 1:
            v = v.reshape(-1)
        v = v.astype(float)
        vmax = np.max(v)
        ex = np.exp(v - vmax)
        return ex / max(ex.sum(), 1e-12)

    def _fallback_single_ids(token_like):
        def one_str_to_id(s):
            if s is None or s == "":
                return []
            ss = s if s[0] == " " else (" " + s.strip())
            ids = tokenizer.encode(ss, add_special_tokens=False)
            return ids if len(ids) == 1 else (ids[-1:] if ids else [])
        if isinstance(token_like, (list, tuple)):
            out = []
            for t in token_like:
                out += one_str_to_id(t) if isinstance(t, str) else []
            return sorted(set(int(i) for i in out))
        return [int(i) for i in one_str_to_id(token_like)]

    def _ids_setdiff(base_ids, remove_ids):
        b = set(int(x) for x in base_ids)
        r = set(int(x) for x in remove_ids)
        return np.array(sorted(b - r), dtype=int)

    def _unwrap_group_result(prefix, res_tuple, counts=None):
        (A_mean_ACT, B_mean_ACT, score_ACT, A_mean_PAS, B_mean_PAS, score_PAS, group_priming_effect) = res_tuple
        d = {
            f"{prefix}_A_mean_ACT": A_mean_ACT, f"{prefix}_B_mean_ACT": B_mean_ACT, f"{prefix}_score_ACT": score_ACT,
            f"{prefix}_A_mean_PAS": A_mean_PAS, f"{prefix}_B_mean_PAS": B_mean_PAS, f"{prefix}_score_PAS": score_PAS,
            f"{prefix}_group_effect": group_priming_effect,
        }
        if counts is not None:
            d[f"{prefix}_nA"], d[f"{prefix}_nB"] = counts
        return d

    def group_normalized_mean_priming_effect(A_ids, B_ids, logp_ACT_post, logp_PAS_post, eps=1e-12):
        p_ACT, p_PAS = _to_probs(logp_ACT_post), _to_probs(logp_PAS_post)
        A, B = np.asarray(list(A_ids), dtype=int), np.asarray(list(B_ids), dtype=int)

        A_mean_ACT = float(np.mean(p_ACT[A])) if len(A) else np.nan
        B_mean_ACT = float(np.mean(p_ACT[B])) if len(B) else np.nan
        A_mean_PAS = float(np.mean(p_PAS[A])) if len(A) else np.nan
        B_mean_PAS = float(np.mean(p_PAS[B])) if len(B) else np.nan

        def _norm(a, b):
            return (a - b) / max(a + b, eps) if (np.isfinite(a) and np.isfinite(b)) else np.nan
        score_ACT = _norm(A_mean_ACT, B_mean_ACT)
        score_PAS = _norm(B_mean_PAS, A_mean_PAS)
        eff = 0.5 * (score_ACT + score_PAS) if (np.isfinite(score_ACT) and np.isfinite(score_PAS)) else np.nan
        return (A_mean_ACT, B_mean_ACT, score_ACT, A_mean_PAS, B_mean_PAS, score_PAS, eff), (int(len(A)), int(len(B)))

    def _lp_patched_by_mode(dest_text, src_cache_obj, mode: str):
        if mode == "subspace":
            return _lp_patched_subspace_firstsent(model, tokenizer, device, layers, U_by_layer, dest_text, src_cache_obj)
        return _lp_patched_whole_firstsent(model, tokenizer, device, layers, dest_text, src_cache_obj)

    def _cache_src(text: str):
        toks, _ = toks_and_strs(tokenizer, text)
        resid_by_layer = cache_resid_pre(model, toks.to(device))
        return {"resid_by_layer": resid_by_layer, "text": text, "T_first": _first_sentence_token_len(tokenizer, text)}

    # The unmatched and within-construction donors are drawn with the module-level `random`.
    # Seed it so two runs pick the same donors: the DO/PO evaluation is seeded as a side effect
    # of loading its diversified primes, but this one was not, and its numbers changed per run.
    random.seed(seed)
    pool_ACT_buckets = _bucket_by_len(tokenizer, [contexts[cid]['ACT'].strip() for cid in cids if 'ACT' in contexts[cid]])
    pool_PAS_buckets = _bucket_by_len(tokenizer, [contexts[cid]['PAS'].strip() for cid in cids if 'PAS' in contexts[cid]])

    def _evaluate_for_mode(mode: str):
        rows_local = []
        skips = {"PAS_within": 0, "ACT_within": 0, "PAS_unmatched": 0, "ACT_unmatched": 0,
                 "PAS_within_construction": 0, "ACT_within_construction": 0}

        for tid in tqdm(tids, desc=f"[Patching ACT/PAS:{mode}] {split}"):
            for cid in cids:
                ACT_ctx_text, PAS_ctx_text, INCONTEXT_act_tok, INCONTEXT_pas_tok = \
                    _build_ACT_PAS_ctx_and_targets(tokenizer, targets[tid], contexts[cid])

                lp_ACT_base = _logp_nohook(model, tokenizer, device, ACT_ctx_text)
                lp_PAS_base = _logp_nohook(model, tokenizer, device, PAS_ctx_text)

                cache_ACT_matched = _cache_src(ACT_ctx_text)  # inject into PAS
                cache_PAS_matched = _cache_src(PAS_ctx_text)  # inject into ACT

                ACT_head = ACT_ctx_text.split(".")[0]
                PAS_head = PAS_ctx_text.split(".")[0]
                tail_pref = ACT_ctx_text.split(".", 1)[1] if "." in ACT_ctx_text else ""

                def add_period_prefix(x):
                    return None if x is None else (x + "." + tail_pref)

                ACT_len = _tok_len(tokenizer, ACT_head)
                PAS_len = _tok_len(tokenizer, PAS_head)
                avoid_ACT = contexts[cid].get('ACT', ACT_ctx_text)
                avoid_PAS = contexts[cid].get('PAS', PAS_ctx_text)

                donor_PAS_within_text = add_period_prefix(_pick_other_same_len_bucketed(pool_PAS_buckets, avoid_PAS, PAS_len))
                donor_ACT_within_text = add_period_prefix(_pick_other_same_len_bucketed(pool_ACT_buckets, avoid_ACT, ACT_len))
                donor_PAS_unmatched_text = add_period_prefix(_pick_other_same_len_bucketed(pool_PAS_buckets, avoid_PAS, PAS_len))
                donor_ACT_unmatched_text = add_period_prefix(_pick_other_same_len_bucketed(pool_ACT_buckets, avoid_ACT, ACT_len))

                cache_PAS_within = _safe_cache_or_none(_cache_src, donor_PAS_within_text)
                cache_ACT_within = _safe_cache_or_none(_cache_src, donor_ACT_within_text)
                cache_PAS_unmatched = _safe_cache_or_none(_cache_src, donor_PAS_unmatched_text)
                cache_ACT_unmatched = _safe_cache_or_none(_cache_src, donor_ACT_unmatched_text)

                cache_ACT_within_construction = cache_ACT_within
                cache_PAS_within_construction = cache_PAS_within

                V = lp_ACT_base.shape[0]
                others_all = _other_ids(V, pas_ids_all, act_ids_all)
                inctx_ACT = in_context_non_syntax_ids(tokenizer, ACT_ctx_text, pas_ids_all, act_ids_all)
                inctx_PAS = in_context_non_syntax_ids(tokenizer, PAS_ctx_text, pas_ids_all, act_ids_all)

                def _attach_three_groups(row_dict, base_ACT, base_PAS):
                    incontext_res, inctx_counts = group_normalized_mean_priming_effect(
                        _fallback_single_ids(INCONTEXT_act_tok), _fallback_single_ids(INCONTEXT_pas_tok), base_ACT, base_PAS)
                    compat_res, compat_counts = group_normalized_mean_priming_effect(act_ids_compat, pas_ids_compat, base_ACT, base_PAS)
                    # Out-of-context: each row's own INCONTEXT verb/aux excluded first, so this is
                    # never re-measuring the repeated token (mirrors DET_ADP_EXCL in DO/PO).
                    act_ids_ooc_excl = _ids_setdiff(act_ids_ooc, _fallback_single_ids(INCONTEXT_act_tok))
                    pas_ids_ooc_excl = _ids_setdiff(pas_ids_ooc, _fallback_single_ids(INCONTEXT_pas_tok))
                    ooc_res, ooc_counts = group_normalized_mean_priming_effect(act_ids_ooc_excl, pas_ids_ooc_excl, base_ACT, base_PAS)
                    row_dict.update(_unwrap_group_result("INCONTEXT", incontext_res, inctx_counts))
                    row_dict.update(_unwrap_group_result("ACT_PAS_COMPAT", compat_res, compat_counts))
                    row_dict.update(_unwrap_group_result("ACT_PAS_OOC", ooc_res, ooc_counts))

                row_base_AP = {"direction_label": "ACT→PAS", "condition": "baseline", "dest_class": "PAS", "dest_text": PAS_ctx_text}
                _attach_three_groups(row_base_AP, lp_ACT_base, lp_PAS_base)
                rows_local.append(row_base_AP)

                row_base_PA = {"direction_label": "PAS→ACT", "condition": "baseline", "dest_class": "ACT", "dest_text": ACT_ctx_text}
                _attach_three_groups(row_base_PA, lp_ACT_base, lp_PAS_base)
                rows_local.append(row_base_PA)

                def _eval_ACT_to_PAS(cond_name, donor_cache):
                    lp_PAS_pat = _lp_patched_by_mode(PAS_ctx_text, donor_cache, mode)
                    topk_PAS = _topk_by_base_prob_other(lp_PAS_base, pas_ids_all, act_ids_all, topk_k)
                    row = {
                        "direction_label": "ACT→PAS", "condition": cond_name, "dest_class": "PAS", "dest_text": PAS_ctx_text,
                        "OTHERS_all.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, others_all)),
                        "OTHERS_topK.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, topk_PAS)),
                        "INCONTEXT.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, np.intersect1d(others_all, inctx_PAS))),
                    }
                    _attach_three_groups(row, lp_ACT_base, lp_PAS_pat)
                    return row

                def _eval_PAS_to_ACT(cond_name, donor_cache):
                    lp_ACT_pat = _lp_patched_by_mode(ACT_ctx_text, donor_cache, mode)
                    topk_ACT = _topk_by_base_prob_other(lp_ACT_base, pas_ids_all, act_ids_all, topk_k)
                    row = {
                        "direction_label": "PAS→ACT", "condition": cond_name, "dest_class": "ACT", "dest_text": ACT_ctx_text,
                        "OTHERS_all.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, others_all)),
                        "OTHERS_topK.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, topk_ACT)),
                        "INCONTEXT.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, np.intersect1d(others_all, inctx_ACT))),
                    }
                    _attach_three_groups(row, lp_ACT_pat, lp_PAS_base)
                    return row

                def _eval_ACT_to_ACT(cond_name, donor_cache):
                    lp_ACT_pat = _lp_patched_by_mode(ACT_ctx_text, donor_cache, mode)
                    topk_ACT = _topk_by_base_prob_other(lp_ACT_base, pas_ids_all, act_ids_all, topk_k)
                    row = {
                        "direction_label": "ACT→ACT", "condition": cond_name, "dest_class": "ACT", "dest_text": ACT_ctx_text,
                        "OTHERS_all.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, others_all)),
                        "OTHERS_topK.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, topk_ACT)),
                        "INCONTEXT.JS": float(_js_on_subset(lp_ACT_base, lp_ACT_pat, np.intersect1d(others_all, inctx_ACT))),
                    }
                    _attach_three_groups(row, lp_ACT_pat, lp_PAS_base)
                    return row

                def _eval_PAS_to_PAS(cond_name, donor_cache):
                    lp_PAS_pat = _lp_patched_by_mode(PAS_ctx_text, donor_cache, mode)
                    topk_PAS = _topk_by_base_prob_other(lp_PAS_base, pas_ids_all, act_ids_all, topk_k)
                    row = {
                        "direction_label": "PAS→PAS", "condition": cond_name, "dest_class": "PAS", "dest_text": PAS_ctx_text,
                        "OTHERS_all.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, others_all)),
                        "OTHERS_topK.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, topk_PAS)),
                        "INCONTEXT.JS": float(_js_on_subset(lp_PAS_base, lp_PAS_pat, np.intersect1d(others_all, inctx_PAS))),
                    }
                    _attach_three_groups(row, lp_ACT_base, lp_PAS_pat)
                    return row

                rows_local.append(_eval_ACT_to_PAS("matched", cache_ACT_matched))
                if cache_ACT_unmatched is not None:
                    rows_local.append(_eval_ACT_to_PAS("unmatched", cache_ACT_unmatched))
                else:
                    skips["ACT_unmatched"] += 1
                if cache_PAS_within is not None:
                    rows_local.append(_eval_ACT_to_PAS("within_const", cache_PAS_within))
                else:
                    skips["PAS_within"] += 1
                if need_within_construction_patching:
                    if cache_PAS_within_construction is not None:
                        rows_local.append(_eval_PAS_to_PAS("within_construction", cache_PAS_within_construction))
                    else:
                        skips["PAS_within_construction"] += 1

                rows_local.append(_eval_PAS_to_ACT("matched", cache_PAS_matched))
                if cache_PAS_unmatched is not None:
                    rows_local.append(_eval_PAS_to_ACT("unmatched", cache_PAS_unmatched))
                else:
                    skips["PAS_unmatched"] += 1
                if cache_ACT_within is not None:
                    rows_local.append(_eval_PAS_to_ACT("within_const", cache_ACT_within))
                else:
                    skips["ACT_within"] += 1
                if need_within_construction_patching:
                    if cache_ACT_within_construction is not None:
                        rows_local.append(_eval_ACT_to_ACT("within_construction", cache_ACT_within_construction))
                    else:
                        skips["ACT_within_construction"] += 1

        rows_local.append({
            "direction_label": "META", "condition": "len_match_skips", "dest_class": "NA", "dest_text": "",
            "PAS_within.skipped": skips["PAS_within"], "ACT_within.skipped": skips["ACT_within"],
            "PAS_unmatched.skipped": skips["PAS_unmatched"], "ACT_unmatched.skipped": skips["ACT_unmatched"],
            "PAS_within_construction.skipped": skips["PAS_within_construction"],
            "ACT_within_construction.skipped": skips["ACT_within_construction"],
        })
        return rows_local

    rows = _evaluate_for_mode(patch_mode)

    def _summarize(rows_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
        num_keys = set()
        for r in rows_list:
            for k, v in r.items():
                if isinstance(v, (int, float, np.floating)):
                    num_keys.add(k)

        by_group = defaultdict(list)
        for r in rows_list:
            if r["direction_label"] == "META":
                continue
            by_group[(r["direction_label"], r["condition"])].append(r)

        summary = {}
        for (direction, cond), grp in by_group.items():
            agg = {}
            for k in sorted(num_keys):
                vals = [g[k] for g in grp if k in g and isinstance(g[k], (int, float, np.floating))]
                if vals:
                    agg[k] = float(np.mean(vals))
            summary.setdefault(direction, {})[cond] = agg

        for direction in set(d for d, _ in by_group.keys()):
            all_rows = [r for (d, _), grp in by_group.items() if d == direction for r in grp]
            agg = {}
            for k in sorted(num_keys):
                vals = [r[k] for r in all_rows if k in r and isinstance(r[k], (int, float, np.floating))]
                if vals:
                    agg[k] = float(np.mean(vals))
            summary[direction]["__overall__"] = agg
        return summary

    summary_by_mode = {patch_mode: _summarize(rows)}

    def _write_csv(path: str, rows_list: List[Dict[str, Any]]):
        if not rows_list:
            return
        fieldnames = sorted({k for r in rows_list for k in r.keys()})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_list)

    _write_csv(str(Path(out_dir) / f"{tag}.{patch_mode}.rows.csv"), rows)

    def _write_summary_tsv(path: str, summ: Dict[str, Dict[str, Dict[str, float]]]):
        with open(path, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["mode", "direction", "condition", "metric", "mean"])
            for mode, s in summ.items():
                for direction, conds in s.items():
                    for cond, metrics in conds.items():
                        for mkey, mval in metrics.items():
                            w.writerow([mode, direction, cond, mkey, f"{mval:.6f}"])

    _write_summary_tsv(str(Path(out_dir) / f"{tag}.summary.tsv"), summary_by_mode)

    return summary_by_mode, rows


def run_subspace_patching_eval_and_plots_ACT_PAS(
    model, tokenizer, U_by_layer: Dict[int, torch.Tensor], layers,
    target_csv: str, context_csv: str,
    out_dir: str, tag: str, file_prefix: str,
    *,
    split: str = "test", seed: int = 42, device: Optional[str] = None,
    need_within_construction_patching: bool = True,
    lang: str = "en", group_tokens: str = "single",
):
    """ACT/PAS analog of run_subspace_patching_eval_and_plots: runs
    evaluate_patching_subspace_different_conditions_ACT_PAS(patch_mode="subspace") for
    `U_by_layer` and saves its rows/summary plus a unified Syntactic Effect + lexical-effect
    plots into `out_dir`, with filenames prefixed by `file_prefix`. Mirrors the DO/PO plot
    family exactly: Dctx (INCONTEXT), Dactpas (ACT_PAS_COMPAT), and Dpos (ACT_PAS_OOC,
    the out-of-context class) are the same D_k preference-contrast diagnostic at three
    granularities, so they're drawn as one "Syntactic Effect" plot with direction encoded as a
    hatch (ACT→PAS solid, PAS→ACT a white-hatched "shadow" of the same color) rather than as
    separate priming/SE plots or separate rows.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    summary_by_mode, rows = evaluate_patching_subspace_different_conditions_ACT_PAS(
        model, tokenizer,
        target_csv=target_csv, context_csv=context_csv,
        patch_mode="subspace",
        layers=layers,
        U_by_layer=U_by_layer,
        split=split, seed=seed, device=device,
        out_dir=out_dir, tag=tag,
        need_within_construction_patching=need_within_construction_patching,
        lang=lang, group_tokens=group_tokens,
    )
    print(f"[saved] {out_dir}/{tag}.subspace.rows.csv")
    print(f"[saved] {out_dir}/{tag}.summary.tsv")

    hm_conditions_plotted = ["baseline", "matched", "unmatched", "within_construction"]
    SE_XLABELS = ["NA", r"$L\bar{S}$", r"$\bar{L}\bar{S}$", r"$\bar{L}S$"]
    JS_XLABELS = [r"$L\bar{S}$", r"$\bar{L}\bar{S}$", r"$\bar{L}S$"]

    SQUARE_FIGSIZE = (6, 6)
    FONT_SIZE = 18
    TITLE_FONT_SIZE = 22

    # Dctx, Dactpas, and Dpos are all the same D_k preference-contrast diagnostic (see the
    # docstring above) applied at three granularities: the per-row INCONTEXT verb/aux marker
    # (ctx), the construction-compatible ACT_PAS_COMPAT sets (actpas), and the out-of-context
    # ACT_PAS_OOC sets (pos) -- so they're one "Syntactic Effect" plot, with
    # direction (ACT→PAS solid, PAS→ACT white-hatched "shadow") replacing what used to be two
    # separate priming plots plus two separate SE plots.
    DIAG_GROUPS = {"Dctx": "INCONTEXT", "Dactpas": "ACT_PAS_COMPAT", "Dpos": "ACT_PAS_OOC"}
    DIAG_COLORS = {"Dctx": "#7570B3", "Dactpas": "#9E9BCA", "Dpos": "#C1BFDD"}
    SE_DIRECTIONS = ["ACT→PAS", "PAS→ACT"]

    def _draw_syntactic_effect(ax, conditions, xlabels, vals_by_series, fontsize, title_fontsize, legend_fontsize):
        x = np.arange(len(conditions))
        series = [(diag, direction) for diag in DIAG_GROUPS for direction in SE_DIRECTIONS]
        n = len(series)
        width = 0.8 / n
        for i, (diag, direction) in enumerate(series):
            vals = vals_by_series[(diag, direction)]
            offset = (i - (n - 1) / 2) * width
            is_shadow = (direction == SE_DIRECTIONS[1])
            ax.bar(x + offset, np.nan_to_num(vals, nan=np.nan), width=width,
                   color=DIAG_COLORS[diag],
                   hatch="///" if is_shadow else None,
                   edgecolor="white" if is_shadow else "none",
                   linewidth=1.0 if is_shadow else 0)
        ax.axhline(0, color="#999", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=fontsize)
        ax.set_ylabel("Normalized probability", fontsize=fontsize)
        ax.tick_params(axis="y", labelsize=fontsize)
        ax.set_title("Syntactic Effect", fontsize=title_fontsize)
        ax.grid(axis="y", alpha=0.25, linestyle=":")

        # Diagnostic color key only (Dctx/Dactpas/Dpos swatches), on the right -- no direction
        # legend here (solid = ACT→PAS, white-hatched "shadow" = PAS→ACT), added externally.
        diag_handles = [Patch(facecolor=DIAG_COLORS[diag], edgecolor="none", label=diag) for diag in DIAG_GROUPS]
        ax.legend(handles=diag_handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  fontsize=legend_fontsize, frameon=False, title="Diagnostic", title_fontsize=legend_fontsize)

    def _syntactic_effect_vals(conditions):
        return {
            (diag, direction): [_get(summary_by_mode, direction, c, f"{group}_group_effect", subspace_whole="subspace") for c in conditions]
            for diag, group in DIAG_GROUPS.items() for direction in SE_DIRECTIONS
        }

    def _paths(name: str):
        return str(Path(out_dir) / f"{file_prefix}_{name}.svg"), str(Path(out_dir) / f"{file_prefix}_{name}.png")

    se_unified_svg, se_unified_png = _paths("syntactic_effect")
    se_vals = _syntactic_effect_vals(hm_conditions_plotted)
    for _p in (se_unified_svg, se_unified_png):
        fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
        _draw_syntactic_effect(ax, hm_conditions_plotted, SE_XLABELS, se_vals,
                                fontsize=FONT_SIZE, title_fontsize=TITLE_FONT_SIZE, legend_fontsize=FONT_SIZE * 0.75)
        fig.tight_layout()
        fig.savefig(_p, bbox_inches="tight", dpi=300)
        plt.close(fig)

    js_conditions_plotted = ["matched", "unmatched", "within_construction"]
    js_samples = js_samples_from_rows(rows)   # per-row JS values -> p-value (H0: JS = 0) written above each bar
    JS_SUPPORT_TYPES_PLOTTED = ["OTHERS_all.JS"]
    js_ymax = 0.10

    js_act_pas_svg, js_act_pas_png = _paths("js_ACT_to_PAS")
    for _p in (js_act_pas_svg, js_act_pas_png):
        plot_js_panels(
            summary_by_mode, direction="ACT→PAS", conditions=js_conditions_plotted, xlabels=JS_XLABELS,
            support_types=JS_SUPPORT_TYPES_PLOTTED, subspace_whole="subspace", ymax=js_ymax, figsize=SQUARE_FIGSIZE,
            fontsize=FONT_SIZE, title_fontsize=TITLE_FONT_SIZE, suptitle="Lexical Effect (ACT→PAS)",
            savepath=_p, show=False,
            js_samples=js_samples,
        )
    js_pas_act_svg, js_pas_act_png = _paths("js_PAS_to_ACT")
    for _p in (js_pas_act_svg, js_pas_act_png):
        plot_js_panels(
            summary_by_mode, direction="PAS→ACT", conditions=js_conditions_plotted, xlabels=JS_XLABELS,
            support_types=JS_SUPPORT_TYPES_PLOTTED, subspace_whole="subspace", ymax=js_ymax, figsize=SQUARE_FIGSIZE,
            fontsize=FONT_SIZE, title_fontsize=TITLE_FONT_SIZE, suptitle="Lexical Effect (PAS→ACT)",
            savepath=_p, show=False,
            js_samples=js_samples,
        )

    print(f"[saved plots] {out_dir}/{file_prefix}_{{syntactic_effect,js_ACT_to_PAS,js_PAS_to_ACT}}.{{svg,png}}")

    # ---- Combined 1x3 summary.png/summary.pdf/summary.svg: the unified Syntactic Effect plot
    # (both directions already merged into it via the hatch) plus the two per-direction Lexical
    # Effect plots -- one row is enough now that direction no longer needs its own row/column.
    summary_row = [se_unified_png, js_act_pas_png, js_pas_act_png]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, p in zip(axes, summary_row):
        ax.imshow(plt.imread(p))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(str(Path(out_dir) / "summary.png"), dpi=300)
    fig.savefig(str(Path(out_dir) / "summary.pdf"))
    fig.savefig(str(Path(out_dir) / "summary.svg"))
    plt.close(fig)
    print(f"[saved summary] {out_dir}/summary.png, {out_dir}/summary.pdf, {out_dir}/summary.svg")

    # ---- one_row_summary.png/pdf/svg: a single row of 2 panels (Syntactic Effect / Lexical
    # Effect), each merging the ACT→PAS and PAS→ACT series into one plot -- one base color,
    # with PAS→ACT drawn as a white-hatched "shadow" of it, matching the Syntactic Effect
    # plot's direction convention. ----
    LE_COLOR = "#D95F02"

    def _merged_bar_panel(ax, conditions, xlabels, vals_by_direction, ylabel, title, ylim=None, js_samples=None):
        x = np.arange(len(conditions))
        width = 0.8 / 6  # match the Syntactic Effect plot's thinner per-bar width
        directions = list(vals_by_direction.keys())
        for i, direction in enumerate(directions):
            vals = vals_by_direction[direction]
            offset = (i - (len(directions) - 1) / 2) * width
            is_shadow = (i == 1)
            ax.bar(x + offset, np.nan_to_num(vals, nan=np.nan), width=width, label=direction,
                   color=LE_COLOR,
                   hatch="///" if is_shadow else None,
                   edgecolor="white" if is_shadow else "none",
                   linewidth=1.0 if is_shadow else 0)
            if js_samples:
                _annotate_p(ax, x + offset, vals, [js_pvalue(js_samples, direction, c, "OTHERS_all.JS") for c in conditions], FONT_SIZE * 0.5)
        ax.axhline(0, color="#999", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=FONT_SIZE)
        ax.set_ylabel(ylabel, fontsize=FONT_SIZE)
        ax.tick_params(axis="y", labelsize=FONT_SIZE)
        ax.set_title(title, fontsize=TITLE_FONT_SIZE)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        if ylim is not None:
            ax.set_ylim(*ylim)

    js_vals_act_pas = [_get(summary_by_mode, "ACT→PAS", c, "OTHERS_all.JS", subspace_whole="subspace") for c in js_conditions_plotted]
    js_vals_pas_act = [_get(summary_by_mode, "PAS→ACT", c, "OTHERS_all.JS", subspace_whole="subspace") for c in js_conditions_plotted]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    _draw_syntactic_effect(axes[0], hm_conditions_plotted, SE_XLABELS, se_vals,
                            fontsize=FONT_SIZE, title_fontsize=TITLE_FONT_SIZE, legend_fontsize=FONT_SIZE * 0.75)
    _merged_bar_panel(axes[1], js_conditions_plotted, JS_XLABELS,
                       {"ACT→PAS": js_vals_act_pas, "PAS→ACT": js_vals_pas_act},
                       "Jensen–Shannon divergence", "Lexical Effect", ylim=(0.0, 0.10), js_samples=js_samples)
    fig.tight_layout()
    fig.savefig(str(Path(out_dir) / "one_row_summary.png"), dpi=300)
    fig.savefig(str(Path(out_dir) / "one_row_summary.pdf"))
    fig.savefig(str(Path(out_dir) / "one_row_summary.svg"))
    plt.close(fig)
    print(f"[saved one-row summary] {out_dir}/one_row_summary.png, {out_dir}/one_row_summary.pdf, {out_dir}/one_row_summary.svg")

    return summary_by_mode, rows
