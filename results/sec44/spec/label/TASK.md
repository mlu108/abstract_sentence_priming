# Labelling task for one or more chunks

You are labelling short English sentences for a linguistics experiment. This is a careful reading task, not a coding task.

You were given a family (`be` or `give`) and one or more chunk numbers (for example `07`). All files are in the folder that contains this file.
For each chunk number NN, one after the other:

1. Read `instructions_<family>.md` (once is enough).
2. Read `chunk_<family>_NN.jsonl`: up to 250 lines, each a JSON object with `id` and `sentence`.
3. Judge every sentence yourself by reading it, exactly as the instructions say. Do NOT write or run any script, regular expression or program to produce
   the labels, and do not use Bash. Do not skip or merge lines.
4. Write your labels with the Write tool to `chunk_<family>_NN.labels.jsonl` in the same folder: one JSON object per line, one line for every id in the
   chunk, in the same order, with exactly the fields the instructions name. No other text in the file.

Finish one chunk completely (file written) before you start the next. Your only task is the labelling; do nothing else.
When done, reply with one line: for each chunk, how many lines you wrote.
