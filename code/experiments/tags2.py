"""H3_TAGS=2: "of" and the genitive 's are POS classes of their own, and 's is scored as a word of its own (before: it was the second token of "monk's", and the loss reads only the first token of a word, so it was NEVER scored).
Import this before tags are used. Without H3_TAGS=2 nothing changes."""
import os
ON = os.environ.get("H3_TAGS") == "2"
if ON:
    import steer                                                            # puts the parent folders on the path
    import tags
    if "of" not in tags.IX:
        old = tags.tag_of; tags.TAGS.extend(["of", "'s"]); tags.IX.update({t: i for i, t in enumerate(tags.TAGS)})
        tags.tag_of = lambda word, xpos, lemma: "of" if word == "of" and xpos == "IN" else "'s" if word in ("'s", "'") and xpos == "POS" else old(word, xpos, lemma)
def split_s(Y, s):
    """[[tokens of a word]] with the token 's as a unit of its own"""
    out = []
    for y in Y: out += [y] if s not in y[1:] else [y[:y.index(s, 1)], [s], *([y[y.index(s, 1) + 1:]] if y[y.index(s, 1) + 1:] else [])]
    return out
