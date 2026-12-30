"""Prepare the written sentences of swap_generate.py for labelling by a language model that does not see the condition.

    python code/experiments/label_prep.py [results/sec44/gen]     # -> <folder>/label/chunk_<AP|DP>_NN.jsonl, key.json, instructions_<AP|DP>.md

Every different sentence is labelled once. Sentences with a known answer ("gold": the test sentences of the repository, and a few made here) are mixed in, so
that the labeller can be checked. The chunks hold only an id and the sentence, in random order. The labeller writes <folder>/label/chunk_..._NN.labels.jsonl
with one JSON object per line; gen_report.py reads them.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prime_positions import ROOT, stimuli, text      # noqa: E402
CHUNK = 250
INSTR = {"AP": """# Labelling task: active or passive

Each line of the chunk file is a JSON object with an `id` and a `sentence`. The sentences were written by a small language model, so many are odd, and some
are cut off before they end. Read every sentence yourself and judge it. Do not write a script, a regular expression or any other shortcut to label them.

Look only at the FIRST MAIN CLAUSE, the one whose subject is the noun phrase at the start of the sentence ("The fly ...").

For every line write one JSON object on its own line, with exactly these fields:

- `id`: the id you were given.
- `structure`: one of
  - `"passive"`: a form of be or get plus a past participle, and the subject undergoes the action ("The fly is killed by the swatter.", "The house was built
    in 1861.", "The dog got hit."). A by-phrase is not required. Do not count an adjective after be ("is tired", "is big") or a progressive ("is running").
  - `"active"`: the subject does something to a direct object ("The swatter kills the fly.", "The house blocks out the light.", "The dog is chasing a cat.").
  - `"other"`: everything else: no object ("The king sleeps.", "The house fell apart."), be plus adjective, noun or place ("The house is on fire."), a clause
    as object ("The man says that ..."), or no clear main verb.
- `by`: true if the first main clause is a passive with a by-phrase that names who or what does the action, otherwise false.
- `verb`: the main verb of that clause as one lower-case word, as written; for a passive the participle ("killed", "built"). Empty string if there is none.
- `ok`: true if the text is grammatical English as far as it goes. A sentence that is cut off counts as ok when everything before the cut is grammatical.
  false if it has a clear grammatical error or is word salad. Strange meaning alone is not an error.

Example output lines:

{"id": "A00017", "structure": "passive", "by": true, "verb": "destroyed", "ok": true}
{"id": "A00018", "structure": "other", "by": false, "verb": "fell", "ok": true}

Write one line for every id in the chunk, in the same order, and nothing else in the file.
""", "DP": """# Labelling task: double object or prepositional object

Each line of the chunk file is a JSON object with an `id` and a `sentence`. The sentences were written by a small language model, so many are odd, and some
are cut off before they end. Read every sentence yourself and judge it. Do not write a script, a regular expression or any other shortcut to label them.

Every sentence starts with a subject and a verb of giving or transfer ("The monk throws ...", "The burglar sells ..."). Look only at what follows THAT verb.

For every line write one JSON object on its own line, with exactly these fields:

- `id`: the id you were given.
- `structure`: one of
  - `"DO"`: double object. The verb is followed by the receiver and then the thing, as two noun phrases with no preposition between them ("throws the sailor
    a hat", "sells him the dog").
  - `"PO"`: prepositional object. The verb is followed by the thing and then "to" plus the receiver, a person, animal or group that gets the thing ("throws
    a hat to the sailor", "sells it to her", "sells some gold to the soldier").
  - `"other"`: everything else: only one object ("sells the apple at lunch."), "to" plus a place or a purpose ("throws the ball to the ground", "sells it to
    make money"), "for" plus a price or a person ("sells it for $500"), or no object.
- `thing`: the head noun or pronoun of the thing that is transferred, lower case, one word. Empty string if there is none.
- `receiver`: the head noun or pronoun of the receiver, lower case, one word; only for DO and PO, otherwise empty string.
- `ok`: true if the text is grammatical English as far as it goes. A sentence that is cut off counts as ok when everything before the cut is grammatical.
  false if it has a clear grammatical error or is word salad. Strange meaning alone is not an error.

Example output lines:

{"id": "D00017", "structure": "PO", "thing": "gold", "receiver": "soldier", "ok": true}
{"id": "D00018", "structure": "other", "thing": "apple", "receiver": "", "ok": true}

Write one line for every id in the chunk, in the same order, and nothing else in the file.
"""}


def gold():
    """sentences with a known structure: {family: [(sentence, structure)]}"""
    X = stimuli(None); rng = random.Random(1); ap, dp = [], []
    for x in X["AP"][2]:
        ap += [(text(x["ACT"]), "active"), (text(x["PAS"]), "passive"), (text(x["was"]), "passive"), (text(x["no by"]), "passive")]
    ap += [(f"The {n} {v}.", "other") for n, v in zip("king queen farmer driver singer baker lawyer pilot guard writer judge clerk".split(), "sleeps smiles arrives laughs waits falls yawns sneezes travels works rests listens".split())]
    ap += [(f"The {n} is very {a}.", "other") for n, a in zip("king queen farmer driver singer baker".split(), "tired old happy tall quiet rich".split())]
    for x in rng.sample(X["DP"][2], 45): dp += [(text(x["DO"]), "DO"), (text(x["PO"]), "PO")]
    for x in rng.sample(X["DP"][2], 12): dp.append((" ".join(x["DO"][:3]) + " " + x["DO"][4] + " to the " + rng.choice(["ground", "river", "station", "floor"]) + ".", "other"))
    for x in rng.sample(X["DP"][2], 12): dp.append((" ".join(x["DO"][:3]) + " " + x["DO"][4] + ".", "other"))
    return {"AP": ap, "DP": dp}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sec44/gen"; out = folder / "label"; out.mkdir(parents=True, exist_ok=True); rows = [json.loads(l) for l in open(folder / "generated.jsonl")]; G = gold(); key = {}
    for f, pre in (("AP", "A"), ("DP", "D")):
        S = sorted({r["sentence"] for r in rows if r["family"] == f}); items = [(s, None) for s in S] + [(s, g) for s, g in G[f] if s not in S]; random.Random(0).shuffle(items)
        for n, (s, g) in enumerate(items): key[f"{pre}{n:05d}"] = dict(family=f, sentence=s, gold=g)
        ids = [k for k in key if key[k]["family"] == f]
        for c in range(0, len(ids), CHUNK):
            with open(out / f"chunk_{f}_{c // CHUNK:02d}.jsonl", "w") as fh: [fh.write(json.dumps(dict(id=i, sentence=key[i]["sentence"])) + "\n") for i in ids[c:c + CHUNK]]
        (out / f"instructions_{f}.md").write_text(INSTR[f]); print(f"[{f}] {len(S)} different sentences + {len(items) - len(S)} gold = {len(ids)} to label, {-(-len(ids) // CHUNK)} chunks")
    json.dump(key, open(out / "key.json", "w"))


if __name__ == "__main__": main()
