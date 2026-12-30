"""Items, word sets and scores shared by every Sequential_DAS script.

One item = a prime pair (ACT / PAS versions of one sentence) and a target subject. The target is always
"The X is", so ONE forward pass gives both next-token predictions:

    <prime>. The student is
                      |  `-- step 2: past participle vs object start
                      `----- step 1: "is"            vs active verb

Step 1 is read before "is" is seen (the model is causal), so it is exactly the "The X" prediction. Both
steps share the prime, and so the same patch: one direction has to explain both.
"""
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from structural_priming.act_pas import load_act_pas                                     # noqa: E402
from structural_priming.act_pas_groups import BE_AUX, TRANSITIVE_VERBS                  # noqa: E402
from structural_priming.data import _split_ids, token_common_prefix                     # noqa: E402

PRIMES = ROOT / "patching_priming_data/priming_act_pas_english_with_adjectives.csv"
TARGETS = ROOT / "patching_priming_data/priming_act_pas_english.csv"
STEPS = (1, 2)
OBJECTIVES = ("incontext", "group")

# Step 2, passive side: participles of common transitive verbs; those of the stimuli are added from the data.
OTHER_PARTICIPLES = """seen found taken made held liked loved hated known wanted needed kept met watched built
bought sold opened closed dropped touched fed hidden lost used visited written read eaten cut owned worn brought
sent taught told asked led joined raised fixed cleaned moved beaten hunted trapped dragged shot robbed killed
destroyed broken lifted attacked""".split()
# Step 2, active side: how an object noun phrase starts. "her" and "his" can also be determiners, which is fine.
OBJECT_STARTS = """the a an this that these those his her its their my your our him them me us it you
someone somebody everyone everybody anyone something everything one another""".split()
# Extra diagnostic after "is", never trained on: "is hurting" (active) vs "is hurt" (passive).
PROGRESSIVES = """hurting pushing helping following chasing attacking calling carrying catching hitting kicking
kissing pulling saving serving striking paying throwing seeing finding taking making holding watching building
buying selling opening closing dropping feeding hiding losing using visiting writing reading eating cutting
bringing sending teaching telling asking leading joining raising moving beating hunting killing breaking""".split()


def words_of(sentence):
    return sentence.strip().rstrip(".").split()


def parse_prime(pair):
    """The four in-context markers of a prime pair:
    ACT "The bird hurts the ...": verb "hurts", then "the";  PAS "The bird is hurt by ...": "is", then "hurt"."""
    act, pas = words_of(pair["ACT"]), words_of(pair["PAS"])
    k = pas.index("is")
    if act[:k] != pas[:k]:
        raise ValueError(f"the two versions have different subjects: {pair}")
    return {"act1": act[k], "act2": act[k + 1], "pas1": "is", "pas2": pas[k + 1]}


class Items:
    def __init__(self, tokenizer, seed=42):
        self.tok = tokenizer
        self.primes, self.targets = load_act_pas(str(PRIMES)), load_act_pas(str(TARGETS))
        self.marks = {i: parse_prime(p) for i, p in self.primes.items()}
        # the same split as every v2 probe, so test sentences are unseen for both
        self.cid = dict(zip(("train", "val", "test"), _split_ids(list(self.primes), seed=seed)))
        self.tid = dict(zip(("train", "val", "test"), _split_ids(list(self.targets), seed=seed)))
        stim = sorted({m["pas2"] for m in self.marks.values()})
        self.groups = {
            1: (self.single(TRANSITIVE_VERBS), self.single(BE_AUX)),
            2: (self.single(OBJECT_STARTS), self.single(stim + OTHER_PARTICIPLES)),
        }
        self.progressive = self.single(PROGRESSIVES)
        for s, (a, p) in self.groups.items():
            if set(a) & set(p):
                raise ValueError(f"step {s}: the two groups share tokens")

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def first(self, word):
        """First token of a word: what the model must produce first to say it (as in v2)."""
        return self.ids(" " + word)[0]

    def single(self, words):
        out = []
        for w in words:
            t = self.ids(" " + w)
            if len(t) == 1 and t[0] not in out:
                out.append(t[0])
        return out

    def subject(self, tid):
        """'The student': what the ACT and PAS versions of the target share."""
        return token_common_prefix(self.tok, self.targets[tid]["ACT"], self.targets[tid]["PAS"]).strip()

    def text(self, cid, form, tid):
        """One period, one space: '<prime>. The X is'."""
        return self.primes[cid][form].strip().rstrip(".") + ". " + self.subject(tid) + " is"

    def prime_len(self, cid, form):
        """Tokens of the prime, including its period."""
        return len(self.ids(self.primes[cid][form].strip().rstrip(".") + "."))

    def contrast(self, objective, step, cid, donor=None):
        """(active ids, passive ids). For "group" the prime's own verb is left out in all its forms (and the
        donor's), so the score cannot rise just because a content word is repeated."""
        m = self.marks[cid]
        if objective == "incontext":
            return [self.first(m[f"act{step}"])], [self.first(m[f"pas{step}"])]
        own = {self.first(self.marks[c][k]) for c in {cid, cid if donor is None else donor} for k in ("act1", "pas2")}
        a, p = self.groups[step]
        return [t for t in a if t not in own], [t for t in p if t not in own]

    def donor(self, cid, form, split, rng):
        """Another prime of the split in `form`, with exactly as many tokens as this one; None if there is none."""
        n = self.prime_len(cid, form)
        c = [d for d in self.cid[split] if d != cid and self.prime_len(d, form) == n
             and self.marks[d]["pas2"] != self.marks[cid]["pas2"]]
        return rng.choice(c) if c else None


def share(lp, act, pas):
    """P(passive) / (P(passive) + P(active)), probabilities summed over each set."""
    return torch.sigmoid(torch.logsumexp(lp[pas], 0) - torch.logsumexp(lp[act], 0))


def two_steps(logits):
    """logits [1, T, V] of '... The X is' -> {1: log-probs after X, 2: log-probs after is}"""
    lp = torch.log_softmax(logits[0, -2:, :].float(), -1)
    return {1: lp[0], 2: lp[1]}
