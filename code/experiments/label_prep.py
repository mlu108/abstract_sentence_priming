"""Prepare the written sentences of swap_generate.py for labelling by a language model that does not see the condition.

    python code/experiments/label_prep.py [results/sec44/gen]     # -> <folder>/label/chunk_<AP|DP>_NN.jsonl, key.json, instructions_<AP|DP>.md
    python code/experiments/label_prep.py results/sec44/spec spec # the same for specificity_generate.py: finer labels, families "be" and "give"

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


INSTR["be"] = """# Labelling task: what follows the subject

Each line of the chunk file is a JSON object with an `id` and a `sentence`. The sentences were written by a small language model, so many are odd, and some
are cut off before they end. Read every sentence yourself and judge it. Do not write a script, a regular expression or any other shortcut to label them.

Look only at the FIRST MAIN CLAUSE, the one whose subject is the noun phrase at the start of the sentence ("The clown ..."). If the clause starts with a modal
(will, can, would, must ...), ignore the modal and judge what follows it.

For every line write one JSON object on its own line, with exactly these fields:

- `id`: the id you were given.
- `structure`: exactly one of
  - `"passive_by"`: be + past participle, the subject undergoes the action, and a by-phrase names who or what does it ("is kicked by the baker").
  - `"passive_short"`: be + past participle, the subject undergoes the action, no such by-phrase ("is kicked once again", "was thrown to the ground").
  - `"get_passive"`: get, gets or got + past participle ("gets kicked by the baker", "got hit").
  - `"progressive"`: be + a verb in -ing ("is kicking the baker", "is standing by the door").
  - `"perfect"`: have, has or had + past participle, active ("has kicked the baker", "has gone home"). ("has been kicked" is a passive.)
  - `"be_adjective"`: be + adjective, also a participle that only describes a state ("is very angry", "is tired").
  - `"be_place"`: be + a prepositional phrase, a place or a noun phrase ("is in the station again", "is a doctor").
  - `"active"`: an ordinary verb (not be, get or have as a helping verb) with a direct object ("kicks the baker", "has a knife", "takes the money").
  - `"other"`: everything else: a verb with no object ("laughs", "falls down"), a verb with only a clause or infinitive ("says that ...", "tries to run"),
    or no clear main verb.
- `verb`: the main verb of that clause as one lower-case word, as written; for a passive or a perfect the participle. Empty string if there is none.
- `ok`: true if the text is grammatical English as far as it goes. A sentence that is cut off counts as ok when everything before the cut is grammatical.
  false if it has a clear grammatical error or is word salad. Strange meaning alone is not an error.

Example output lines:

{"id": "B00017", "structure": "passive_short", "verb": "thrown", "ok": true}
{"id": "B00018", "structure": "other", "verb": "laughs", "ok": true}

Write one line for every id in the chunk, in the same order, and nothing else in the file.
"""
INSTR["give"] = """# Labelling task: what follows a verb of giving

Each line of the chunk file is a JSON object with an `id` and a `sentence`. The sentences were written by a small language model, so many are odd, and some
are cut off before they end. Read every sentence yourself and judge it. Do not write a script, a regular expression or any other shortcut to label them.

Every sentence starts with a subject and one of the verbs sends, throws or offers ("The clown throws ..."). Look only at what follows THAT verb.

For every line write one JSON object on its own line, with exactly these fields:

- `id`: the id you were given.
- `structure`: exactly one of
  - `"DO"`: the receiver and then the thing, two noun phrases with no preposition between them ("throws the baker a box", "sends him a letter").
  - `"PO"`: the thing and then "to" + the receiver, a person, animal or group that gets the thing ("throws a box to the baker", "sends it to her").
  - `"to_place"`: the thing and then "to" + a place or a thing that is not a receiver ("throws a box to the floor", "sends him to the hospital").
  - `"for_person"`: the thing and then "for" + a person, animal or group ("throws a party for the baker").
  - `"other_pp"`: the thing and then another prepositional phrase: on, in, into, at, from, with, over, out of ..., or "for" + a price or purpose
    ("throws a box on the floor", "sends it in the mail", "offers it for $5").
  - `"one_object"`: one object and then the sentence ends, or goes on with "and", a comma or a new clause ("throws a punch.", "offers a reward, and ...").
  - `"other"`: everything else: no object ("throws up"), an infinitive or a clause right after the verb ("offers to help", "sends that ...").
- `thing`: the head noun or pronoun of the thing, lower case, one word. Empty string if there is none.
- `receiver`: the head noun or pronoun of the receiver, lower case, one word; only for DO, PO and for_person, otherwise empty string.
- `ok`: true if the text is grammatical English as far as it goes. A sentence that is cut off counts as ok when everything before the cut is grammatical.
  false if it has a clear grammatical error or is word salad. Strange meaning alone is not an error.

Example output lines:

{"id": "G00017", "structure": "PO", "thing": "box", "receiver": "baker", "ok": true}
{"id": "G00018", "structure": "one_object", "thing": "punch", "receiver": "", "ok": true}

Write one line for every id in the chunk, in the same order, and nothing else in the file.
"""
OWN = {"be": {"active": "active", "passive": "passive_by", "short passive": "passive_short", "get-passive": "get_passive", "progressive": "progressive", "perfect": "perfect", "adjective": "be_adjective", "is + place": "be_place",
              "by-locative": "progressive", "intransitive": "other"},
       "give": {"DO": "DO", "PO": "PO", "for-dative": "for_person", "goal": "to_place", "V NP PP (on)": "other_pp", "active": "one_object"}}       # the label of each donor kind's own structure


def gold_spec():
    """template sentences of the other half, with a known label"""
    import os; os.environ.setdefault("H3_END", "2")
    from inventory import V, template
    G = {"be": [(" ".join(template(k, 1, 100 + i)), c) for k, c in OWN["be"].items() for i in range(8)], "give": []}
    for i in range(10):
        subj, v = template("active", 1, 200 + i)[0], V["dat"][1][i % 3]; rest = lambda k: " ".join(template(k, 1, 200 + i)[1].split()[1:])
        G["give"] += [(f"{subj} {v} {rest(k)}", c) for k, c in OWN["give"].items()]
    return G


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
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sec44/gen"; spec = len(sys.argv) > 2 and sys.argv[2] == "spec"; folder = folder if folder.is_absolute() else ROOT / folder
    out = folder / "label"; out.mkdir(parents=True, exist_ok=True); rows = [json.loads(l) for l in open(folder / "generated.jsonl")]; G = gold_spec() if spec else gold(); key = {}
    for f, pre in ((("be", "B"), ("give", "G")) if spec else (("AP", "A"), ("DP", "D"))):
        S = sorted({r["sentence"] for r in rows if r["family"] == f}); items = [(s, None) for s in S] + [(s, g) for s, g in G[f] if s not in S]; random.Random(0).shuffle(items)
        for n, (s, g) in enumerate(items): key[f"{pre}{n:05d}"] = dict(family=f, sentence=s, gold=g)
        ids = [k for k in key if key[k]["family"] == f]
        for c in range(0, len(ids), CHUNK):
            with open(out / f"chunk_{f}_{c // CHUNK:02d}.jsonl", "w") as fh: [fh.write(json.dumps(dict(id=i, sentence=key[i]["sentence"])) + "\n") for i in ids[c:c + CHUNK]]
        (out / f"instructions_{f}.md").write_text(INSTR[f]); print(f"[{f}] {len(S)} different sentences + {len(items) - len(S)} gold = {len(ids)} to label, {-(-len(ids) // CHUNK)} chunks")
    json.dump(key, open(out / "key.json", "w"))


if __name__ == "__main__": main()
