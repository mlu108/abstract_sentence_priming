"""P(tag | next token), so that a next-token distribution can be summed into a distribution over part-of-speech tags.

Counts come from UD English EWT (Penn tags, all three parts). Tags are fine: VBN, VBG, VBD, VBZ apart; forms of "be", "by" and "to" are
their own tags. An ambiguous word is split by its corpus counts ("hurt" is part VB, part VBN). Words of the stimuli get 2 extra counts for
the form they have there. Words not in the corpus use their ending; word pieces and the rest go to OTHER."""
from collections import Counter, defaultdict
import torch
from seq_items import OTHER_PARTICIPLES, ROOT
from structural_priming.act_pas_groups import TRANSITIVE_VERBS
MERGE = {"NN": "NOUN", "NNS": "NOUN", "NNP": "NOUN", "NNPS": "NOUN", "PRP": "PRON", "EX": "PRON", "PRP$": "DET", "DT": "DET", "PDT": "DET", "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
         "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "RP": "PREP", "IN": "PREP", "TO": "to", "MD": "MODAL", "VB": "VB", "VBP": "VB", "VBD": "VBD", "VBG": "VBG", "VBN": "VBN", "VBZ": "VBZ",
         "CC": "CONJ", "WP": "WH", "WDT": "WH", "WRB": "WH", "WP$": "WH", "CD": "NUM", ".": "PUNCT", ",": "PUNCT", ":": "PUNCT", "-LRB-": "PUNCT", "-RRB-": "PUNCT", "``": "PUNCT", "''": "PUNCT", "HYPH": "PUNCT"}
TAGS = sorted(set(MERGE.values())) + ["BE", "by", "OTHER"]; IX = {t: i for i, t in enumerate(TAGS)}


def tag_of(word, xpos, lemma):
    if lemma == "be" and xpos.startswith("V"): return "BE"
    if word in ("by", "to") and xpos in ("IN", "TO", "RP", "RB"): return word
    return MERGE.get(xpos, "OTHER")


def lexicon(participles=(), verbs=()):
    c = defaultdict(Counter)
    for part in ("train", "dev", "test"):
        for line in open(ROOT / f"external_data/ud_english_ewt/en_ewt-ud-{part}.conllu", encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) == 10 and f[0].isdigit(): w = f[1].lower(); c[w][tag_of(w, f[4], f[2].lower())] += 1
    for w in {*participles, *OTHER_PARTICIPLES}: c[w]["VBN"] += 2
    for w in {*verbs, *TRANSITIVE_VERBS}: c[w]["VBZ"] += 2
    return c


def matrix(tok, V, lex):
    """[V, tags], rows sum to 1."""
    ends = {e: Counter() for e in ("ed", "ing", "ly", "s")}
    for w, k in lex.items():
        for e in ends:
            if len(w) > len(e) + 2 and w.endswith(e): ends[e].update(k); break
    M = torch.zeros(V, len(TAGS))
    for t in range(V):
        s = tok.decode([t]); w = s.strip().lower()
        k = lex.get(w) if w and (s[0] == " " or not w[0].isalnum()) else None
        if k is None and s[:1] == " " and w.isalpha() and len(w) > 5: k = next((c for e, c in ends.items() if w.endswith(e)), None)
        if not k: M[t, IX["OTHER"]] = 1
        else:
            for g, n in k.items(): M[t, IX[g]] = n
    return M / M.sum(1, keepdim=True)
