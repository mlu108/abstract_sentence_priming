# Labelling task: what follows the subject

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
