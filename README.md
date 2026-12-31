# An abstract sentence representation for structural priming (GPT-2 small)

After *The bird is hurt by the boy*, GPT-2 finds another passive sentence more likely, even with different words. We look for a subspace that carries the **structure** of a sentence but not its **content words**, and test whether it explains this priming effect.

**[Read the report](report/abstract_sentence_report_jointtraining.pdf)**

- **Joint training** (all 12 layers share one loss, rank 64, λ = 0.5) is the main model.
- **Per-layer training** (every layer trained alone, rank 64, λ = 3) is the comparison in Appendix B.

This repository has the trained probes, the training code, the training data, and every experiment of the report.

## 1. Install

Python 3.10. Using the probes works on a CPU. Training and the experiments need a GPU; we used one NVIDIA RTX A6000 (48 GB) or A100 per job.

```bash
pip install -r requirements.txt
```

GPT-2 small is downloaded from Hugging Face the first time.

## 2. Use the trained probes

```bash
python probe.py          # demo: swap the subspace of one prime into another
```

```python
from probe import load_model, load_probe, coordinates, logprob, next_words

model = load_model()
U = load_probe("joint")          # or "perlayer".  [12 layers, 768, 64], orthonormal columns

A = "The monk gives the very old sailor a hat."        # context
B = "The clown shows a small cake to the teacher."           # donor: other structure, same number of tokens

coordinates(model, U, A)                                              # A inside the subspace: [12, tokens, 64]
logprob(model, " The doctor hands an apple to the boxer.", A)                  # log P(next sentence | A)
logprob(model, " The doctor hands an apple to the boxer.", A, donor=B, U=U)    # the same, with B's values inside the subspace
next_words(model, A, " The doctor hands", donor=B, U=U)
```

Three things to know:

1. **Context and donor must have the same number of tokens.** Token *t* gets the values of token *t*; the first token is never changed.
2. **Use all 12 layers of the joint probe together.** They were trained as a team. A single layer of the per-layer probe can be used alone (`layers=[7]`).
3. **Load the model with `load_model()`.** The subspaces belong to the plain GPT-2 residual stream before each layer, which equals `hidden_states[l]` of the Hugging Face model. TransformerLens changes this stream by default (`center_writing_weights`, `fold_ln`); then the swaps are slightly wrong, without any error.

`probes/` also has every other setting we trained: `joint_r{rank}_l{λ}`, `perlayer_r{rank}_l{λ}`, and two more training seeds (43, 44) of the two main models, e.g. `load_probe("perlayer", seed=43)` or `load_probe("joint_r64_l2")`. The two `allwords` probes also penalise function words. They are only used as part of the statistical correction.

## 3. Train the probes yourself

```bash
bash download_data.sh                     # treebanks, 60 MB, checked against our versions
python code/jobs.py run train_joint       # about 7 minutes on one GPU
python code/jobs.py run train_perlayer    # 4 jobs of about 15 minutes, 3 layers each
```

New probes are saved in `my_probes/`, so ours are not overwritten. Test yours against ours, random subspaces and the whole representation:

```bash
MINE=my_probes/joint_r64_l0.5/seed42 python code/jobs.py run mine       # about 10 minutes, results in results/mine/
```

Other settings: call the training script directly.

```bash
H3_END=2 H3_TAGS=2 H3_CONTENT=1 python code/experiments/train_struct.py --data struct_equal.pt \
    --rank 64 --lam 0.5 --layers joint --seed 42 --name my_setting      # --layers 0,1,...,11 = every layer alone
```

`H3_CONTENT=1` penalises content words only. The loss itself is in `Swaps.run` and `Swaps.words_kl` in [`train_struct.py`](code/experiments/train_struct.py).

## 4. Reproduce the report

The results of our runs are in `results/`, so all numbers and figures can be made **without a GPU**:

```bash
python code/jobs.py run report            # -> results/numbers/*.txt, report/figs_joint/, report/figs_perlayer/
cd report && bash build.sh                # the PDF (needs pdflatex)
```

To run an experiment again, start its group. `python code/jobs.py list` shows every command. Run `download_data.sh` first.

| Report section | Group | Jobs |
|---|---|---|
| 2.1 Training pairs | `data` | 1 |
| 2.3 Training | `train_joint`, `train_perlayer` | 1 + 4 |
| 2.5 Tuning of rank and λ | `train_tuning`, then `tuning` | 29 + 12 |
| 3.2 Structural and lexical effect | `effects`; also `joint`, `perlayer` | 4 |
| 3.3 Specificity | `specificity` | 4 |
| 3.4 Single layers | `layer`; also `joint`, `perlayer` | 1 |
| 4.1 Priming and leakage against 20 random subspaces | `stats` | 20 |
| 4.2 Three training seeds | `train_seeds`, then `seeds` | 10 + 5 |
| 4.3–4.5 Frames, tokens, steering | `joint`, `perlayer` | 12 + 28 |
| 3.5 Sweep of λ | `train_sweep`, then `sweep` | 21 + 16 |
| Appendix A: clusters in every layer | `clusters` | 9 |
| Appendix B: joint against per-layer training | no new jobs (`stats`, `effects`, `report`) | |
| Appendix C: effect against steering strength | `curve` (30 minutes each), then `generated` | 4 + 4 |
| Section 4.5: does steering a structure raise that structure the most? | `cross` | 4 |
| Appendix D: steering with the clusters | `clusters`, then `cluster_steer` (10 minutes each), then `generated` | 9 + 9 + 9 |
| Numbers and figures | `report` (`generated` needs spaCy) | 17 + 2 |

- **Time:** most jobs take 1 to 8 minutes, training jobs 5 to 20. `python code/jobs.py run stats` runs a group one by one; `run stats 3` runs only job 3. On a Slurm cluster use [`slurm_example.sh`](slurm_example.sh).
- **Order:** `perlayer` before `joint` (they share the steering baselines), and `report` last.
- **Overwriting:** the groups overwrite the files in `results/`. `git checkout results` brings ours back.
- **Your probes in every test:** `PROBES=my_probes python code/jobs.py run stats`. Probes that you have not trained are taken from `probes/`.
- **What to expect:** in a clean copy, retraining the joint probe and layer 7 gave exactly our probes, and the experiments we reran agreed with ours to about three digits. The *sampled* sentences of Section 4.5 are different on another GPU type (ours: A100; rerun: RTX A6000). The conclusions stayed the same, but single percentages moved, e.g. modals 29% instead of 41%. The numbers in the text of the report are typed in by hand from `results/numbers/`.

To rebuild the training pairs from raw web text (optional; spaCy in its own environment, see `requirements-spacy.txt`):

```bash
bash download_data.sh text
cp data/owt.parquet /some/folder/ && python code/experiments/harvest_pos.py /some/folder/owt.parquet 8 100000   # -> /some/folder/pos_pool.jsonl
POOL=/some/folder python code/jobs.py run data                                                                   # -> /some/folder/struct_equal.pt
```

## 5. What is where

```
probe.py                  load and use the probes
probes/                   {name}/seed{S}/joint.pt or layer0.pt ... layer11.pt, with training logs
code/jobs.py              every experiment as a list of commands
code/experiments/         one script per experiment; files marked "Helper module" are only imported
data/                     pos_pool.jsonl (sentences grouped by structure), struct_equal.pt (the training pairs)
results/                  results of our runs; results/numbers/ has the readable summaries
report/                   the PDF with its LaTeX files and figures
patching_priming_data/    the classic priming sentences
structural_priming/       small package for loading models and priming sentences
```

Names in the code: `AP` = active/passive, `DP` = DO/PO, `GEN` = 's/of; `classic` = short experimental primes, `real` = natural primes; `sep` = per-layer training.

## 6. Sources

- **Web text:** [Elriggs/openwebtext-100k](https://huggingface.co/datasets/Elriggs/openwebtext-100k), a part of OpenWebText. `data/` contains single sentences from it.
- **Treebanks:** [Universal Dependencies](https://universaldependencies.org) English EWT, GUM, LinES, ParTUT, PUD and GENTLE. They are downloaded, not included, because each has its own licence.
- **Classic priming sentences:** based on the materials of Hartsuiker et al. (active/passive) and Schoonbaert et al. (DO/PO).
