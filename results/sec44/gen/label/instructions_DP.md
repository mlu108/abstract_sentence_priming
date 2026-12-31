# Labelling task: double object or prepositional object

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
