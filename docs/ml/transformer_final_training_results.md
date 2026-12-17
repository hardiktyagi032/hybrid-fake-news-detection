# Transformer final training (notebook 01w): results

Date: 13 December 2026 · Notebook: `notebooks/01w_modernbert_winner_kaggle.ipynb`
· Platform: Kaggle, one Tesla T4 (16 GB) · Data: `tf-clean-1.1` · Model:
ModernBERT-base (ADR 0006).

The version ran three trainings in one background session (about 50 minutes):

| Run | Purpose | Training data | Weights kept |
|---|---|---|---|
| **W1_modernbert_full** | the final model | all four training datasets | yes (`runs/W1_modernbert_full/best/` in the Kaggle version output) |
| L1_modernbert_noISOT | leave-one-dataset-out check | IFND, BharatGather, LIAR endpoints | no |
| L2_modernbert_noIFND | leave-one-dataset-out check | ISOT, BharatGather, LIAR endpoints | no |

Settings were the approved configuration (`transformer_training_config.md`):
512 tokens (head 382 + tail 128), headline dropout 0.4, effective batch 32
(micro-batch 16 × accumulation 2 on the T4), learning rate 5e-5, warmup 0.06,
fp16, selection by mean per-dataset validation macro-F1, early-stopping
patience 2. A quick-test pass of all three runs (10 steps each) succeeded
before the full version was started.

## 1. Final model W1

### Training

W1 was planned as four "blocks". Each block is a fresh balanced sample of
about 26,900 texts (ISOT 10k, IFND 10k, BharatGather 4k, LIAR endpoints 4k,
each split 50/50 real/fake), so the model sees different examples each epoch
instead of repeating the same sample. Across the four blocks this is 107,568
training rows (54,227 unique texts), or 3,362 optimizer steps.

| Step | Block | Selection score | ISOT F1 | IFND F1 | BharatGather F1 | Validation loss |
|---|---|---|---|---|---|---|
| 420 | 0.5 | 0.893 | 0.997 | 0.855 | 0.826 | 0.186 |
| 840 | 1.0 | 0.946 | 0.997 | 0.942 | 0.898 | 0.080 |
| **1,260** | **1.5** | **0.972** | 1.000 | 0.960 | 0.956 | **0.054** |
| 1,680 | 2.0 | 0.958 | 1.000 | 0.928 | 0.945 | 0.085 |
| 2,100 | 2.5 | 0.949 | 0.999 | 0.940 | 0.907 | 0.094 |

The selection score is computed on a capped validation subset (at most 1,500
texts per dataset).

**Early stopping ended training at step 2,100 (62% of the plan).** The best
checkpoint is step 1,260, after about 1.5 blocks or 40,000 texts. After that
the validation score and loss both got worse, so more training was starting to
overfit. The saved model is the step-1,260 checkpoint.

Timing: 19.8 minutes of training, 0.48 s per optimizer step, inference about
141 documents per second on the T4.

### Results on the full validation set

| Set | n | Macro-F1 | ROC-AUC | Fake recall | False-positive rate | Brier |
|---|---|---|---|---|---|---|
| **In-domain validation** | 8,682 | **0.982** | **0.997** | 0.975 | **1.1%** | 0.013 |
| Screening S4 (ModernBERT, 12k sample), for comparison | 8,682 | 0.977 | ~0.995 | – | – | ~0.02 |
| Indian Fake News (diagnostic) | 1,195 | 0.209 | 0.116 | 0.002 | 7.7% | 0.732 |
| Indian Fake News fact-check slice (diagnostic) | 676 | 0.015 | 0.084 | 0.010 | – | 0.984 |

The larger, re-sampled training data improved in-domain quality slightly
over screening (F1 0.977 → 0.982, Brier 0.02 → 0.013). Indian Fake News
remains inverted, as in screening (finding F4: its labels call debunking
articles "fake"). It stays a diagnostic, not a benchmark.

The test split has not been used. It is first used in notebook 02.

## 2. Leave-one-dataset-out checks

Each check trains on all datasets except one, then scores the held-out
dataset (its train and validation rows, capped at 10,000 texts), which the
model has never seen. L1 and L2 each trained on about 11,900 texts for four
epochs; their best checkpoints were picked on validation of the datasets they
did train on (L1 best selection 0.954, L2 0.990).

| Never-seen dataset | Run | n | Macro-F1 | **ROC-AUC** | Fake recall | False-positive rate | Brier |
|---|---|---|---|---|---|---|---|
| ISOT | L1 | 10,000 | 0.501 | **0.796** | 0.160 | 2.1% | 0.361 |
| IFND | L2 | 10,000 | 0.426 | **0.684** | 0.860 | 65.3% | 0.484 |
| BharatGather | S4 (screening) | 3,797 | 0.419 | 0.501 | – | – | ~0.42 |

In-domain validation of the same runs: L1 macro-F1 0.944, L2 0.997.

### What this shows

1. **On a never-seen source, hard predictions fail.** Macro-F1 is 0.43–0.50,
   which is at or below the classical models' leave-one-dataset-out macro-F1
   (about 0.54, Hardik's evaluation). F1 is the only metric available for that
   comparison.
2. **The two failures go in opposite directions.** Without ISOT in training,
   the model calls almost every ISOT article real (fake recall 16%). Without
   IFND, it calls most IFND articles fake (false-positive rate 65%). The model
   judges a new source by how close its writing style is to the "real" or
   "fake" side of the sources it knows.
3. **Some signal does transfer.** AUC is clearly above chance on ISOT (0.80)
   and IFND (0.68). The model still ranks fake above real more often than not,
   but the 0.5 decision threshold sits in the wrong place for a new source.
   For BharatGather (screening) there was no transfer at all (AUC 0.50).
4. **Conclusion, unchanged from screening:** the limit is in the data (each
   dataset has its own style and its own meaning of "fake"), not in the
   architecture. The transformer is a strong signal for content similar to its
   training sources and a weak one elsewhere.

### Side observation (one run, not a finding)

L1, the run trained without ISOT, does **not** show the Indian Fake News
inversion: its AUC is 0.73 on that set and 0.83 on its fact-check slice,
against 0.12 and 0.08 for W1 and 0.22 and 0.25 for L2. This suggests the
inversion is linked to ISOT's style of "real" news (Reuters wire copy) and not
only to the label definition. It rests on one run and changes no decision.

## 3. Consequences

- **Final model:** W1 (`runs/W1_modernbert_full/best/`, with
  `model_card.json`) in the Kaggle output of notebook 01w, version 1.
  Notebook 02 reads it from there.
- **Reporting:** quote both numbers. In-domain macro-F1 0.98 describes content
  like the training sources; never-seen macro-F1 0.43–0.50 (AUC 0.68–0.80)
  describes unfamiliar sources. In-domain accuracy must not be presented as
  system accuracy.
- **Fusion (XGBoost):** use the transformer's **calibrated probability**, not
  its 0/1 label, as one feature among several. The AUC results show the
  ranking carries information even where the threshold does not.
- **Verification** of claims from unfamiliar sources rests on retrieval (RAG)
  and NLI, as in ADR 0006.
- **Notebook 02:** test-set evaluation; temperature-scaling calibration fitted
  on validation; best-threshold analysis on the never-seen sets; comparison
  with the classical models; fact-check slice; contemporary 2026 claims.

## Files

`results_01w.zip` (backup in Drive `reports/`): `reports/01w_log.md`,
`reports/01w_summary.csv`, and for each run `metrics.json`, `run_config.json`,
`log.md` and per-set prediction files (`predictions_*.parquet`). The model
weights are not in the zip; they stay in the Kaggle version output.
