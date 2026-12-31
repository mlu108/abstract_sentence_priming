# Labelling task: active or passive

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
