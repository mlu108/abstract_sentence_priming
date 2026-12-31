# Section 4.4: where in the prime does the subspace act, and what does GPT-2 write after a swap?

First-look results on GPT-2 small with the joint probe of the report (`joint_r64_l0.5`, seed 42), classic primes only. They were run on a laptop, so they use a
part of the report's prime-target pairs and three random subspaces instead of 20. No training is involved. The full versions need a GPU (commands below).

## The score used here

The report's score, "% of priming moved", compares a prime that got a donor of the other structure with the same prime left alone. It reads 50% when a swap
only wipes out the prime's own structure. The tables here therefore also give the **donor effect**: the prime is held fixed and a donor of the other structure
is compared with a donor of the same structure. 0 = the donor's structure makes no difference, 100 = it decides as much as a real prime.
Donor effect = moved + (change of priming with a same-structure donor) / 2.

## Experiments

| Question | Script (in `code/experiments/`) | Results here |
|---|---|---|
| Which tokens of the prime carry the effect? Parts of the prime, one token at a time, the donor's tokens in random order, one average value | `prime_positions.py`, tables `positions_report.py`, figures `positions_plot.py` | `prime_positions_cap200.pt` + `prime_positions_cap200_one.pt` (merge both), `.txt`, `.csv`, `_AP/_DP/_GEN.png` |
| Which token of the prime moves which word of the next sentence? | `prime_by_target.py` | `prime_by_target.pt`, `prime_by_target.txt` |
| Which words of the next sentence carry the priming score? (from the saved `results/rep/joint_final/prime_words.pt`, no model needed) | `target_words_report.py` | `target_words.txt` |
| What does GPT-2 write after a swapped prime: structure, grammaticality, variety, copied words | `swap_generate.py`, `label_prep.py`, `gen_report.py` | `gen/generated.jsonl`, `gen/label/`, `gen/report.txt` |
| Specificity in written text: does a donor raise its own structure most? 16 donor kinds (template sentences of `inventory.py`) | `specificity_generate.py`, `label_prep.py ... spec`, `specificity_report.py` | `spec/generated.jsonl`, `spec/label/`, `spec/report.txt` |

## What they show (first look)

- The structure is carried token by token and depends on the order of the tokens. With the donor's tokens in random order the donor effect falls from
  67 / 60 / 72% (ACT/PAS, DO/PO, 's/of) to 52 / 23 / 21%. The final period carries 8 / 2 / 1%, and one average value per sentence 28 / 7 / 19%.
- In ACT/PAS the effect sits at "is" and the participle. In DO/PO and 's/of it sits mostly at the nouns with their determiners and adjectives, and the
  trained subspace is hardly above random subspaces part by part.
- A token of the prime mostly moves its own kind of word in the next sentence (is -> is, participle -> participle, 's -> 's).
- In written text (sentence completion, 240 sentences per condition): after an active prime with a passive donor GPT-2 writes 25% passives, against 12%
  with an active donor (real primes: 28% and 9%; random subspaces: 10% and 11%). The passives use as many different verbs as after a real passive prime,
  95% of the sentences are grammatical, and words of the donor are written less often than with random subspaces. DO/PO goes the same way but is weaker.

- Specificity (180 written sentences per donor kind and condition; "lift" = % after this donor kind minus the mean % after the other kinds). For ten kinds
  that differ in the verb form (active, passive with and without by, get-passive, progressive, perfect, is + adjective, is + place, "is sitting by",
  intransitive) the own structure has the largest lift for 7 of 10 kinds with the trained subspace (real primes 9 of 10, random subspaces 4 of 10); the mean
  lift of the own structure is +9 points (real +20, random +3), and the whole table correlates r = 0.85 with the real primes' table. A passive donor raises
  passives and not other "is ..." continuations; the by-phrase and "gets" are not carried. For six kinds that differ in the objects (DO, PO, for-dative,
  to + place, object + on-phrase, one object) there is no specificity: 1 of 6, mean lift +1 (real primes 4 of 6 and +5).

## How to run

```bash
# full versions (GPU): all pairs of the report, 20 random subspaces, three training seeds
python code/experiments/prime_positions.py --full --random 20 --seeds 42,43,44
python code/experiments/positions_report.py            # tables, and a .csv
python code/experiments/positions_plot.py              # one figure per construction
python code/experiments/prime_by_target.py
python code/experiments/target_words_report.py

# what was run for the files here (laptop, --device mps)
python code/experiments/prime_positions.py --cap 200 --out results/sec44/prime_positions_cap200.pt
python code/experiments/prime_positions.py --cap 200 --only one:1,one:2,...,one:11 --pos-random --pos-same --out results/sec44/prime_positions_cap200_one.pt
python code/experiments/positions_report.py results/sec44/prime_positions_cap200.pt results/sec44/prime_positions_cap200_one.pt
python code/experiments/prime_by_target.py --cap 150

# written text
python code/experiments/swap_generate.py --pairs 60 --samples 4     # -> results/sec44/gen/generated.jsonl
python code/experiments/label_prep.py                               # -> results/sec44/gen/label/chunk_*.jsonl, instructions_*.md, key.json
#   label every chunk with a language model that follows instructions_<AP|DP>.md and writes chunk_*.labels.jsonl
python code/experiments/gen_report.py

# specificity in written text (needs H3_END=2 in the environment for the template module)
H3_END=2 python code/experiments/specificity_generate.py --items 60 --samples 3   # -> results/sec44/spec/generated.jsonl
H3_END=2 python code/experiments/label_prep.py results/sec44/spec spec           # chunks, instructions_be.md, instructions_give.md, TASK.md is the labeller's brief
H3_END=2 python code/experiments/specificity_report.py
```

The scripts need the packages of `requirements.txt` only (no treebanks, no spaCy) and choose CUDA, MPS or CPU themselves.

## Labels of the written sentences

The 5,474 sentences (the 5,239 different ones among the 5,280 written, plus 235 with a known answer) were labelled by Claude Haiku, one chunk of 250 per call,
following `gen/label/instructions_AP.md` and `instructions_DP.md`. The 9,084 sentences of the specificity test were labelled the same way, with the finer
label sets of `spec/label/instructions_be.md` and `instructions_give.md` (139 of 140 known sentences right). The labeller saw only an id and the sentence, never the condition. It labelled 234 of the
235 sentences with a known answer correctly. Borderline cases (for example "is located", "tries to reach them") were not always decided the same way in
different chunks; the chunks are random with respect to the condition, so this adds noise and no bias.

## Limits

- Three random subspaces for the swaps (two for the written text), and they differ a lot. 150 to 200 prime-target pairs per construction; 60 prime pairs for
  the written text, so its intervals are wide.
- The equal-length primes add adjectives ("very small"), in different numbers for the two forms.
- For `prime_positions.py` and `prime_by_target.py` the donors are the report's, which are not filtered for words shared with the next sentence.
  `swap_generate.py` does filter them.
- `prime_by_target.txt` uses the report's score, without intervals.
