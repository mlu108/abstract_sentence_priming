"""
Central model selection + model-tagged output paths.

Pick the model with the MODEL environment variable (default: gpt2-small):

    MODEL=gpt2-small  python das_subspace_patching_priming.py      # GPT-2 small (default)
    MODEL=bgpt-en-nl  python das_subspace_patching_priming.py      # B-GPT_en_nl_sequential
    MODEL=bgpt-en-es  python das_subspace_patching_priming.py      # B-GPT_en_es_sequential
    MODEL=bgpt-en-nl BGPT_REVISION=128000 python ...                # a different checkpoint

Every results / probe directory is suffixed with the model tag, e.g. DAS_results_gpt2/,
learned_syntax_subspaces_DAS_gpt2/, DAS_results_bgpt-en-nl-main/, so runs from different models
never overwrite each other. Use `tagged("DAS_results")` to build such a path.
"""
import json
import os
import re
from pathlib import Path
from typing import Optional

MODEL = os.environ.get("MODEL", "gpt2-small")
BGPT_REVISION = os.environ.get("BGPT_REVISION", "main")

# B-GPT (Arnett et al.): bilingual GPT-2-architecture models, English first then the second
# language ("sequential"). MODEL=bgpt-<pair>; a bare "bgpt" means en-nl, the first one used here.
BGPT_HF_IDS = {
    "en-nl": "catherinearnett/B-GPT_en_nl_sequential",
    "en-es": "catherinearnett/B-GPT_en_es_sequential",
}
BGPT_HF_ID = BGPT_HF_IDS["en-nl"]


def bgpt_pair(model_name: str = MODEL) -> str:
    """'bgpt-en-es' -> 'en-es'; 'bgpt' / 'bgpt-en-nl' -> 'en-nl'."""
    m = re.search(r"b-?gpt[-_]?([a-z]{2})[-_]([a-z]{2})", model_name.lower())
    pair = f"{m.group(1)}-{m.group(2)}" if m else "en-nl"
    if pair not in BGPT_HF_IDS:
        raise ValueError(f"No B-GPT model known for {pair!r}; known: {sorted(BGPT_HF_IDS)}")
    return pair


def bgpt_hf_id(model_name: str = MODEL) -> str:
    return BGPT_HF_IDS[bgpt_pair(model_name)]


def is_bgpt(model_name: str = MODEL) -> bool:
    return "bgpt" in model_name.lower() or "b-gpt" in model_name.lower()


def model_tag(model_name: str = MODEL) -> str:
    if is_bgpt(model_name):
        return f"bgpt-{bgpt_pair(model_name)}-{BGPT_REVISION}"
    if "gpt2" in model_name.lower():
        return "gpt2" if model_name.lower() in ("gpt2", "gpt2-small") else model_name.lower()
    return model_name.replace("/", "_")


def tagged(base_dir: str, model_name: str = MODEL) -> str:
    """'DAS_results' -> 'DAS_results_<model_tag>'."""
    return f"{base_dir}_{model_tag(model_name)}"


# The sentences are built with this one seed for every probe: which determiners replace the
# originals in the prime sentences, and which filler sentences the steering scripts draw. Only the
# train/val/test split follows a probe's training seed (see probe_split_seed), so every script
# puts the same text behind a given prime id whichever probe it evaluates.
STIMULUS_SEED = 42

_SEED_RE = re.compile(r"seed(\d+)")


def recorded_seed(probe_dir) -> Optional[int]:
    """The training seed in the `run_config.json` that training writes into a probe's folder, or
    None for a probe saved before run records existed."""
    try:
        record = json.loads((Path(str(probe_dir)) / "run_config.json").read_text(encoding="utf-8"))
        seed = record["options"]["seed"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else None


def probe_split_seed(probe_dir, default: Optional[int] = 42, *, strict: bool = True) -> Optional[int]:
    """The seed a probe was trained with: from its run record, else from its folder name
    (`..._seed36_...`, for probes saved before run records existed), else `default`.

    The train/val/test split is derived from the training seed, so a probe has to be evaluated
    with the seed it was trained with: with any other seed, some of its training items land in
    the "test" split. The record comes first because a folder can be named anything
    (`--save_dir my_probe`), and a name without a seed would otherwise mean 42.

    If the record and the folder name both give a seed and they differ, the folder was renamed or
    copied over another probe; `strict` stops there rather than guess (the record wins otherwise)."""
    recorded = recorded_seed(probe_dir)
    m = _SEED_RE.search(Path(str(probe_dir)).name)
    named = int(m.group(1)) if m else None
    if strict and recorded is not None and named is not None and recorded != named:
        raise SystemExit(
            f"{probe_dir}: its run_config.json says it was trained with seed {recorded}, but its folder "
            f"name says seed {named}. Pass --seed to say which split to evaluate it on.")
    if recorded is not None:
        return recorded
    return named if named is not None else default


def refuse_to_overwrite_probe(save_dir, overwrite: bool = False) -> None:
    """Stop before training into a folder that already holds a trained probe.

    The folder name is derived from the training options, so rerunning a training command lands
    on the existing probe and replaces it -- and the results already saved for that probe then
    belong to vectors that no longer exist. Pass --overwrite (or a different --save_dir) to
    train anyway."""
    existing = sorted(Path(save_dir).glob("U_layer*.npy"))
    if existing and not overwrite:
        raise SystemExit(
            f"{save_dir} already holds a trained probe ({len(existing)} U_layer*.npy files). "
            f"Pass --save_dir to train somewhere else, or --overwrite to replace it.")
