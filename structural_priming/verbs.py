"""Which word is the verb: saved annotations for the ACT/PAS sentences.

The ACT/PAS code needs two things from each sentence: the first verb or auxiliary of its first
clause (the in-context word), and its main verbs (the "all ACT words" set). It used to work these
out at run time with spaCy, silently falling back to suffix rules when spaCy was missing, so the
numbers depended on what happened to be installed.

An annotations file fixes the answer per sentence. `make_act_pas_verb_annotations.py` writes one
from any of three sources -- spaCy, the fallback rules, or a language model behind an
OpenAI-compatible chat endpoint -- and `--verb-annotations FILE` makes a run use it. With a file,
neither spaCy nor a model is needed at run time, and the same file gives the same numbers anywhere.
Without one, the scripts behave as before.

File layout:
    {"meta": {"source": ..., ...},
     "sentences": {"<sentence>": {"first_verb": "is", "main_verbs": ["pushed"]}, ...}}
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

_ACTIVE: Optional[Dict[str, dict]] = None     # the sentences table of the file in use, or None
_ACTIVE_INFO: Optional[dict] = None

_WORD_STRIP = ",'\"“”()[]{}:;.!?"


def _key(text: str) -> str:
    return " ".join(str(text).split())


def _words(text: str) -> List[str]:
    return [w.strip(_WORD_STRIP) for w in text.split() if w.strip(_WORD_STRIP)]


# ------------------------------------------------------------------ reading and writing files
def load_annotations(path) -> Dict[str, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {_key(k): v for k, v in data["sentences"].items()}


def save_annotations(path, sentences: Dict[str, dict], **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"meta": {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "n_sentences": len(sentences), **meta},
              "sentences": {k: sentences[k] for k in sorted(sentences)}}
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def use_annotations(path) -> dict:
    """Make every verb lookup in this process read from `path` (several files: comma-separated,
    pooled). Returns what to put in the run record."""
    global _ACTIVE, _ACTIVE_INFO
    paths = [p for p in str(path).split(",") if p.strip()]
    table, infos = {}, []
    for p in paths:
        raw = Path(p).read_bytes()
        part = load_annotations(p)
        clash = [k for k in part if k in table and table[k] != part[k]]
        if clash:
            raise SystemExit(f"{p} annotates {clash[0]!r} differently from an earlier file")
        table.update(part)
        meta = json.loads(raw.decode("utf-8")).get("meta", {})
        infos.append({"path": str(p), "sha256": hashlib.sha256(raw).hexdigest(),
                      "source": meta.get("source"), "n_sentences": len(part)})
    _ACTIVE = table
    _ACTIVE_INFO = infos[0] if len(infos) == 1 else {
        "path": ",".join(i["path"] for i in infos), "files": infos, "n_sentences": len(table)}
    return dict(_ACTIVE_INFO)


def stop_using_annotations() -> None:
    global _ACTIVE, _ACTIVE_INFO
    _ACTIVE, _ACTIVE_INFO = None, None


def _entry(text: str) -> Optional[dict]:
    if _ACTIVE is None:
        return None
    try:
        return _ACTIVE[_key(text)]
    except KeyError:
        raise SystemExit(
            f"No verb annotation for the sentence {_key(text)!r} in {_ACTIVE_INFO['path']}. "
            f"Re-create the file with make_act_pas_verb_annotations.py so it covers the current stimuli.") from None


def first_verb(text: str) -> Optional[str]:
    """' <word>' for the first verb or auxiliary of the first clause, or None when no file is in use
    (the caller then works it out itself, as before)."""
    e = _entry(text)
    return None if e is None else " " + e["first_verb"]


def main_verbs(text: str) -> Optional[List[str]]:
    """The sentence's main verbs as written, or None when no file is in use."""
    e = _entry(text)
    return None if e is None else list(e["main_verbs"])


# ------------------------------------------------------------------ command-line glue
# Exact first verbs of every English ACT/PAS stimulus sentence, from the sentence templates
# (make_act_pas_verb_annotations.py --source template). It agrees with spaCy's tagger on every
# sentence both cover; the suffix rules used without spaCy pick nouns such as "king" or "lightning".
_DATA = Path(__file__).resolve().parent.parent / "patching_priming_data"
DEFAULT_ANNOTATIONS = str(_DATA / "act_pas_verb_annotations_english.json")
SPANISH_ANNOTATIONS = str(_DATA / "act_pas_verb_annotations_spanish.json")
# Several files may be given, comma-separated; their sentences are pooled (English and Spanish
# sentences never coincide).
DEFAULT_ANNOTATION_FILES = f"{DEFAULT_ANNOTATIONS},{SPANISH_ANNOTATIONS}"
NO_FILE = "none"


def add_option(parser) -> None:
    parser.add_argument("--verb-annotations", "--verb_annotations", dest="verb_annotations", default=DEFAULT_ANNOTATION_FILES,
                        help="A file from make_act_pas_verb_annotations.py that says which words are verbs. "
                             f"'{NO_FILE}': work it out at run time with spaCy, or with suffix rules if spaCy's "
                             "en_core_web_sm is not installed.")


def activate(args) -> dict:
    """Apply `--verb-annotations`; returns the fields for the run record. Without a file, warns when
    the run is about to use the fallback rules."""
    path = getattr(args, "verb_annotations", None)
    if path and str(path).lower() != NO_FILE:
        return {"verb_annotations": use_annotations(path)}
    # No file this time: drop any file an earlier call in the same process put in use, or the run
    # would keep reading it while its record says none was used.
    stop_using_annotations()
    from structural_priming.act_pas import warn_if_no_spacy_tagger
    return {"verb_annotations": None, "spacy_tagger": warn_if_no_spacy_tagger()}


# ------------------------------------------------------------------ making annotations
def check(sentence: str, entry: dict) -> List[str]:
    """What is wrong with one annotation ([] if nothing): every answer must be a word of the sentence."""
    problems, words = [], _words(sentence)
    fv = entry.get("first_verb")
    if not isinstance(fv, str) or fv not in words:
        problems.append(f"first_verb {fv!r} is not a word of the sentence")
    mv = entry.get("main_verbs")
    if not isinstance(mv, list) or not all(isinstance(v, str) for v in mv):
        problems.append("main_verbs is not a list of words")
    else:
        problems += [f"main verb {v!r} is not a word of the sentence" for v in mv if v not in words]
    return problems


LLM_INSTRUCTIONS = """You are annotating English sentences for a psycholinguistics experiment.

For each numbered sentence give:
- "first_verb": the first verb or auxiliary verb in the sentence's first clause, exactly as written. \
An auxiliary counts: in "The girl is pushed by the boy." the answer is "is"; in "The boy pushes the girl." it is "pushes".
- "main_verbs": every main (lexical) verb in the sentence, exactly as written, in order. Leave out \
auxiliaries and modals (is, are, was, has, will, can, ...). A passive participle is a main verb: \
in "The girl is pushed by the boy." the answer is ["pushed"].

Copy each word exactly as it appears in the sentence, with the same capitalisation and no punctuation.

Reply with one JSON object and nothing else, mapping each sentence number to its answer:
{"1": {"first_verb": "...", "main_verbs": ["..."]}, "2": {...}}

Sentences:
"""


def _parse_json_object(reply: str) -> dict:
    """The JSON object in a model's reply, tolerating code fences and stray text around it."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(reply[start:end + 1])


def annotate_with_llm(sentences: Iterable[str], call: Callable[[str], str], *, batch_size: int = 20,
                      retries: int = 2, verbose: bool = True) -> Dict[str, dict]:
    """Ask a language model. `call` takes the prompt text and returns the reply text: any function
    will do (see `openai_chat_call` for an OpenAI-compatible endpoint).

    Every answer is checked against its sentence (`check`); sentences with a malformed or
    impossible answer are asked again, one at a time, and the run stops if they are still wrong
    after `retries` attempts. Nothing is guessed."""
    todo = sorted({_key(s) for s in sentences})
    out: Dict[str, dict] = {}

    def ask(batch: List[str]) -> Dict[str, List[str]]:
        prompt = LLM_INSTRUCTIONS + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(batch))
        failed: Dict[str, List[str]] = {}
        try:
            answers = _parse_json_object(call(prompt))
        except Exception as e:                       # an unusable reply fails the whole batch
            return {s: [f"unusable reply: {e}"] for s in batch}
        for i, s in enumerate(batch):
            entry = answers.get(str(i + 1))
            problems = ["no answer"] if not isinstance(entry, dict) else check(s, entry)
            if problems:
                failed[s] = problems
            else:
                out[s] = {"first_verb": entry["first_verb"], "main_verbs": list(entry["main_verbs"])}
        return failed

    failed: Dict[str, List[str]] = {}
    for a in range(0, len(todo), batch_size):
        failed.update(ask(todo[a:a + batch_size]))
        if verbose:
            print(f"[llm] {min(a + batch_size, len(todo))}/{len(todo)} sentences asked, {len(failed)} to re-ask", file=sys.stderr)
    for _ in range(retries):                         # re-ask the failures one sentence at a time
        still = {}
        for s in sorted(failed):
            still.update(ask([s]))
        failed = still
        if not failed:
            break
    if failed:
        lines = "\n".join(f"  {s!r}: {'; '.join(p)}" for s, p in sorted(failed.items()))
        raise SystemExit(f"The model's answer was still unusable for {len(failed)} sentence(s):\n{lines}\n"
                         f"Fix these by hand in the output file, or try another model.")
    return out


def openai_chat_call(model: str, *, api_key: str, base_url: str = "https://api.openai.com/v1",
                     temperature: Optional[float] = None, timeout: float = 120.0) -> Callable[[str], str]:
    """A `call` for `annotate_with_llm` that posts to an OpenAI-compatible chat-completions endpoint.

    Uses only the standard library, so nothing has to be installed. `temperature` is sent only if
    given (some models accept only their default)."""
    url = base_url.rstrip("/") + "/chat/completions"

    def call(prompt: str) -> str:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            body["temperature"] = temperature
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"{url} answered HTTP {e.code}: {detail}") from None
        return data["choices"][0]["message"]["content"]

    return call


def annotate_with_code(sentences: Iterable[str], *, use_spacy: bool) -> Dict[str, dict]:
    """The answers the ACT/PAS code itself gives: with spaCy's tagger (`use_spacy=True`, which must
    then be installed) or with the fallback rules."""
    from structural_priming import act_pas
    if use_spacy and not act_pas.spacy_tagger_available():
        raise SystemExit("spaCy's en_core_web_sm tagger is not installed:  pip install spacy && "
                         "python -m spacy download en_core_web_sm   (or use --source rules / --source llm)")
    saved = (act_pas._SPACY_NLP_ACTPAS, act_pas._SPACY_POS_ACTPAS, _ACTIVE, _ACTIVE_INFO)
    stop_using_annotations()
    if not use_spacy:
        act_pas._SPACY_NLP_ACTPAS = act_pas._SPACY_POS_ACTPAS = None
    try:
        out = {}
        for s in sorted({_key(s) for s in sentences}):
            out[s] = {"first_verb": act_pas._pick_first_verb_token_string(s, None).strip(),
                      "main_verbs": list(act_pas._extract_surface_main_verbs_actpas(s))}
        return out
    finally:
        act_pas._SPACY_NLP_ACTPAS, act_pas._SPACY_POS_ACTPAS = saved[0], saved[1]
        globals()["_ACTIVE"], globals()["_ACTIVE_INFO"] = saved[2], saved[3]


_BE_FORMS = {"am", "is", "are", "was", "were",
             "es", "son", "era", "eran", "fue", "fueron"}     # Spanish "ser"
_DETERMINERS = {"The", "El", "La", "Los", "Las"}             # sentence-initial
_AGENT_MARKERS = {"by", "por"}
_AGENT_ARTICLES = {"the", "el", "la", "los", "las"}


def annotate_by_template(pairs: Iterable[tuple]) -> Dict[str, dict]:
    """Exact answers for the ACT/PAS stimulus templates, from (active, passive) pairs.

    The passive reads "The <subject> <be> <participle> [particle] by the <agent>." (Spanish: "El
    <subject> es <participle> por el <agent>."), so its first verb is the form of "be"/"ser" and
    its main verb the participle. The active starts with either the
    passive's subject (priming_act_pas_english*.csv: "The bird hurts the rabbit." / "The bird is
    hurt by the rabbit.") or its agent (hartsuiker_*: "The swatter kills the fly." / "The fly is
    killed by the swatter."), so its verb is the word right after that noun phrase. A pair that
    fits neither pattern stops the run instead of being guessed at."""
    out = {}
    for act, pas in pairs:
        act, pas = _key(act), _key(pas)
        pw, aw = _words(pas), _words(act)
        try:
            i_aux = next(i for i, w in enumerate(pw) if w.lower() in _BE_FORMS)
            i_by = max(i for i, w in enumerate(pw) if w.lower() in _AGENT_MARKERS)
        except (StopIteration, ValueError):
            raise SystemExit(f"not a passive of the expected form: {pas!r}") from None
        subject, agent = pw[1:i_aux], pw[i_by + 2:]
        if (pw[0] not in _DETERMINERS or aw[0] not in _DETERMINERS or len(pw) <= i_by + 1
                or pw[i_by + 1] not in _AGENT_ARTICLES or not subject or not agent):
            raise SystemExit(f"not of the form 'The ... <be> ... by the ...': {act!r} / {pas!r}")
        for np_ in (subject, agent):
            if aw[1:1 + len(np_)] == np_ and len(aw) > 1 + len(np_):
                verb = aw[1 + len(np_)]
                break
        else:
            raise SystemExit(f"cannot find the verb of {act!r} from its passive {pas!r}")
        entries = {act: {"first_verb": verb, "main_verbs": [verb]},
                   pas: {"first_verb": pw[i_aux], "main_verbs": [pw[i_aux + 1]]}}
        for sentence, entry in entries.items():
            problems = check(sentence, entry)
            if problems or out.get(sentence, entry) != entry:
                raise SystemExit(f"{sentence!r}: {problems or 'annotated two different ways'}")
            out[sentence] = entry
    return dict(sorted(out.items()))


def differences(a: Dict[str, dict], b: Dict[str, dict]) -> List[tuple]:
    """(sentence, field, value in a, value in b) wherever two annotation tables disagree."""
    out = []
    for s in sorted(set(a) | set(b)):
        ea, eb = a.get(s), b.get(s)
        if ea is None or eb is None:
            out.append((s, "(sentence)", "present" if ea else "missing", "present" if eb else "missing"))
            continue
        for field in ("first_verb", "main_verbs"):
            if ea[field] != eb[field]:
                out.append((s, field, ea[field], eb[field]))
    return out
