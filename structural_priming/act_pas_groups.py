"""The ACT/PAS word groups: one definition for training and evaluation.

The same three granularities as DO/PO. At the position after the target's subject ("... The
cat"), an active continues with a verb and a passive with an auxiliary, so each group is a pair
of token sets, one for ACT and one for PAS:

  Dctx    (in-context)                  ACT: the prime's own verb        PAS: the prime's own auxiliary ("is")
  Dactpas (construction-compatible)     ACT: transitive verbs            PAS: forms of "be"
  Dpos    (out-of-context, same POS)    ACT: intransitive verbs          PAS: the other auxiliaries

The construction-compatible and out-of-context sets do not overlap: Dpos asks whether the
priming reaches verbs and auxiliaries that could not start the primed construction. (In DO/PO
the Dpos classes are every determiner and every adposition, so they include the Ddopo markers.)

Only words that are one token (with their leading space) can be scored at the next-token
position, so `group_ids` keeps those and reports how many it dropped. TRANSITIVE_VERBS contains
every verb of the ACT/PAS stimuli (they all alternate with a passive here, including the
prepositional ones: shouts at, barks at, bows to, spits on), plus common transitive verbs.
INTRANSITIVE_VERBS has verbs that take no direct object.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np

BE_AUX = ["am", "is", "are", "was", "were", "be", "been", "being"]
OTHER_AUX = ["have", "has", "had", "do", "does", "did",
             "will", "would", "shall", "should", "can", "could", "may", "might", "must"]

# Third person singular present, the form that follows a singular subject.
STIMULUS_VERBS = [
    # priming_act_pas_english.csv / priming_act_pas_english_with_adjectives.csv
    "applauds", "attacks", "barks", "bites", "blames", "bows", "brushes", "bumps", "calls",
    "carries", "catches", "challenges", "chases", "cheers", "fights", "follows", "frightens",
    "grabs", "greets", "helps", "hits", "honors", "hugs", "hurts", "inspires", "kicks", "kisses",
    "licks", "mocks", "nudges", "pays", "pecks", "pinches", "praises", "pulls", "pushes", "quotes",
    "rescues", "saves", "scares", "scratches", "serves", "shouts", "slaps", "sniffs", "spits",
    "splashes", "stings", "strikes", "tackles", "teases", "thanks", "throws", "tickles", "tricks",
    "trusts", "warns",
    # hartsuiker_english_act_pas_stims*.csv
    "alarms", "approaches", "attracts", "breaks", "demolishes", "destroys", "kills", "knocks",
    "lifts", "runs", "soaks", "suffocates", "tows", "transports", "wakes",
]
OTHER_TRANSITIVE_VERBS = [
    "sees", "finds", "takes", "makes", "gets", "holds", "likes", "loves", "hates", "knows",
    "wants", "needs", "keeps", "meets", "watches", "builds", "buys", "sells", "opens", "closes",
    "drops", "touches", "feeds", "hides", "loses", "uses", "visits", "writes", "reads", "eats",
    "cuts", "owns", "wears", "brings", "sends", "teaches", "tells", "asks", "leads", "joins",
    "raises", "fixes", "cleans", "moves", "beats", "hunts", "traps", "drags", "shoots", "robs",
]
TRANSITIVE_VERBS = STIMULUS_VERBS + OTHER_TRANSITIVE_VERBS

INTRANSITIVE_VERBS = [
    "arrives", "falls", "dies", "exists", "happens", "laughs", "smiles", "lies", "rises",
    "appears", "disappears", "occurs", "remains", "waits", "goes", "comes", "stays", "belongs",
    "seems", "emerges", "sits", "stands", "cries", "collapses", "travels", "sweats", "persists",
    "matters", "rests", "sleeps", "lives", "listens", "looks", "talks", "works", "agrees",
    "complains", "succeeds", "screams", "departs", "struggles", "behaves", "responds", "reacts",
    "proceeds", "pauses", "retires", "apologizes", "participates", "cooperates", "sneezes",
    "yawns", "faints", "vanishes", "wanders", "kneels", "frowns", "giggles", "sighs", "weeps",
]

GROUP_WORDS: Dict[str, List[str]] = {
    "act_compat": TRANSITIVE_VERBS,
    "pas_compat": BE_AUX,
    "act_ooc": INTRANSITIVE_VERBS,
    "pas_ooc": OTHER_AUX,
}

# ---------------------------------------------------------------- Spanish
# Passive: "El perro es perseguido por el gato." -- "ser" + participle. The forms of "estar" are
# in neither PAS group: "está herido" is a stative passive, so they are neither clearly
# construction-compatible nor clearly out of it.
SER_AUX_ES = ["es", "son", "era", "eran", "fue", "fueron", "será", "serán", "sería", "ser",
              "sido", "siendo", "soy", "eres", "somos"]
OTHER_AUX_ES = ["ha", "han", "había", "habían", "habrá", "puede", "pueden", "podía", "podría",
                "debe", "deben", "debía", "debería", "suele", "suelen", "va", "van"]
STIMULUS_VERBS_ES = [   # priming_act_pas_spanish*.csv
    "abofetea", "abraza", "aclama", "acosa", "advierte", "agarra", "agradece", "aplaude", "araña",
    "arrastra", "asusta", "ataca", "atrapa", "ayuda", "besa", "carga", "cepilla", "choca", "cita",
    "cosquillea", "culpa", "derriba", "desafía", "elogia", "empuja", "enfrenta", "engaña", "escupe",
    "golpea", "hiere", "honra", "increpa", "inspira", "lame", "llama", "molesta", "muerde",
    "olfatea", "paga", "patea", "pellizca", "persigue", "pica", "picotea", "rescata", "respeta",
    "reverencia", "ridiculiza", "salpica", "saluda", "salva", "sigue", "sirve",
]
OTHER_TRANSITIVE_VERBS_ES = [
    "ve", "encuentra", "toma", "hace", "tiene", "sostiene", "ama", "odia", "conoce", "necesita",
    "guarda", "busca", "compra", "vende", "abre", "cierra", "toca", "alimenta", "esconde",
    "pierde", "usa", "visita", "escribe", "lee", "come", "bebe", "corta", "rompe", "mata", "lleva",
    "trae", "envía", "enseña", "construye", "mueve", "lanza", "caza", "dispara", "roba", "mira",
]
INTRANSITIVE_VERBS_ES = [
    "llega", "cae", "muere", "existe", "sucede", "ocurre", "ríe", "sonríe", "duerme", "aparece",
    "desaparece", "permanece", "viene", "pertenece", "parece", "surge", "llora", "nada",
    "trabaja", "vive", "tose", "bosteza", "estornuda", "suspira", "viaja", "descansa", "sale",
    "entra", "crece", "nace", "brilla", "tiembla", "camina", "grita", "habla", "baila", "canta",
    "salta", "corre", "regresa",
]

GROUP_WORDS_BY_LANG: Dict[str, Dict[str, List[str]]] = {
    "en": GROUP_WORDS,
    "es": {
        "act_compat": STIMULUS_VERBS_ES + OTHER_TRANSITIVE_VERBS_ES,
        "pas_compat": SER_AUX_ES,
        "act_ooc": INTRANSITIVE_VERBS_ES,
        "pas_ooc": OTHER_AUX_ES,
    },
}
LANGS = tuple(GROUP_WORDS_BY_LANG)

# ---------------------------------------------------------------- stimulus files
DATA_DIR = Path(__file__).resolve().parent.parent / "patching_priming_data"
_FILE_STEM = {"en": "priming_act_pas_english", "es": "priming_act_pas_spanish"}


def targets_csv(lang: str = "en") -> str:
    """The target pairs of a language (no adjectives; the same for every model)."""
    return f"patching_priming_data/{_FILE_STEM[lang]}.csv"


def primes_csv(lang: str = "en", model_name: str = None) -> str:
    """The adjective-padded primes of a language, length-matched for one model's tokenizer:
    priming_act_pas_<language>_with_adjectives.csv for GPT-2, ..._with_adjectives_<model tag>.csv
    for any other model (make_act_pas_adjective_primes.py writes them)."""
    from structural_priming.model_config import MODEL, model_tag
    tag = model_tag(model_name or MODEL)
    suffix = "" if tag == "gpt2" else f"_{tag}"
    return f"patching_priming_data/{_FILE_STEM[lang]}_with_adjectives{suffix}.csv"


def single_token_ids(words, tokenizer) -> List[int]:
    """Ids of the words that are one token with a leading space, in order, without repeats.
    (A word whose one token is its sentencepiece form, as in B-GPT, counts too.)"""
    out = []
    for w in words:
        ids = tokenizer.encode(" " + w.strip(), add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in out:
            out.append(int(ids[0]))
    return out


TOKEN_MODES = ("single", "first")
MIN_PREFIX_CHARS = 3
# A prefix token that is itself one of these words is dropped too (" con" starts "conoce" but is
# mostly the preposition).
PREFIX_STOPWORDS = {"con", "por", "para", "sin", "del", "los", "las", "una", "uno", "que", "como",
                    "sus", "les", "nos", "muy", "tan", "mas", "más", "the", "and", "for", "but"}


def first_token_ids(words_by_group: Dict[str, List[str]], tokenizer) -> Dict[str, List[int]]:
    """Each word stands for its first token -- the token a model must produce first to say it, as
    for the INCONTEXT marker. For a tokenizer that splits most of a language's verbs (GPT-2 on
    Spanish: " persigue" = " pers" + "igue"). Rules, so a prefix token cannot stand for two groups:
      - a token that is a whole word of a group belongs to that group only (" son" is "son", not
        the start of "sonríe"; " ha" is "ha", not the start of "habla");
      - a prefix token shared by two groups is dropped (" des": desafía / desaparece);
      - a prefix token shorter than MIN_PREFIX_CHARS characters, or one that is a function word
        (PREFIX_STOPWORDS), is dropped (" a", " el", " p", " con"): such pieces start too many
        unrelated words."""
    whole, prefix = {}, {}
    for g, words in words_by_group.items():
        for w in words:
            ids = tokenizer.encode(" " + w.strip(), add_special_tokens=False)
            if not ids:
                continue
            t = int(ids[0])
            (whole if len(ids) == 1 else prefix).setdefault(t, set()).add(g)
    owner = {t: gs for t, gs in whole.items() if len(gs) == 1}
    for t, gs in prefix.items():
        if t in whole:
            continue
        piece = tokenizer.decode([t]).strip()
        if len(gs) == 1 and len(piece) >= MIN_PREFIX_CHARS and piece.lower() not in PREFIX_STOPWORDS:
            owner[t] = gs
    out = {g: [] for g in words_by_group}
    for g, words in words_by_group.items():
        for w in words:
            ids = tokenizer.encode(" " + w.strip(), add_special_tokens=False)
            if ids and owner.get(int(ids[0])) == {g} and int(ids[0]) not in out[g]:
                out[g].append(int(ids[0]))
    return out


def default_token_mode(lang: str, model_name: str = None) -> str:
    """'first' for Spanish under GPT-2 (only 2-6 words per group are one GPT-2 token), else
    'single', as DO/PO does."""
    from structural_priming.model_config import MODEL, is_bgpt
    model_name = model_name or MODEL
    return "first" if lang == "es" and not is_bgpt(model_name) else "single"


def group_ids(tokenizer, verbose: bool = False, lang: str = "en", token_mode: str = "single") -> Dict[str, List[int]]:
    """{'act_compat', 'pas_compat', 'act_ooc', 'pas_ooc'} -> token ids for one language.
    token_mode 'single': only words that are one token; 'first': see first_token_ids. Stops if two
    groups share a token."""
    words_by_group = GROUP_WORDS_BY_LANG[lang]
    if token_mode == "single":
        ids = {name: single_token_ids(words, tokenizer) for name, words in words_by_group.items()}
    elif token_mode == "first":
        ids = first_token_ids(words_by_group, tokenizer)
    else:
        raise ValueError(f"token_mode must be one of {TOKEN_MODES}, not {token_mode!r}")
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(ids[a]) & set(ids[b])
            if shared:
                raise ValueError(f"ACT/PAS groups {a} and {b} share tokens: "
                                 f"{sorted(tokenizer.decode([t]) for t in shared)}")
    if verbose:
        for name, words in words_by_group.items():
            print(f"[ACT/PAS groups, {lang}, {token_mode} tokens] {name}: {len(ids[name])} tokens "
                  f"for {len(set(words))} words: {[tokenizer.decode([t]) for t in ids[name]][:12]}...")
    return ids


def as_array(ids) -> np.ndarray:
    return np.array(sorted(set(int(i) for i in ids)), dtype=int)
