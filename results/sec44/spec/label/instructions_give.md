# Labelling task: what follows a verb of giving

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
