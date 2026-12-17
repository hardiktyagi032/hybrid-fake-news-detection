# Transformer training configuration (screening and winner)

Approved by the project owner on 11 December 2026 for the smoke test and the
four screening runs; the winner's full run (ModernBERT, ADR 0006) was approved
on 13 December 2026. Data: `tf-clean-1.1` (see `docs/ml/transformer_data_audit.md`
and ADR 0005). Notebooks: `01_transformer_train` (Colab), `01k_transformer_train_kaggle`,
`01w_modernbert_winner_kaggle` (Kaggle).

## Models

| | DeBERTa-v3 | ModernBERT |
|---|---|---|
| Checkpoint | `microsoft/deberta-v3-base` | `answerdotai/ModernBERT-base` |
| Tokenizer | saved copy, `models/tokenizers/deberta_v3_base` | saved copy, `models/tokenizers/modernbert_base` |
| Peak learning rate | 2e-5 | 5e-5 |

Each model uses the learning rate commonly reported for it on classification
tasks. ModernBERT is usually fine-tuned with higher rates. Everything else is
identical between the two models.

## Input

- **Text:** title + body (`text` column). 0 = real, 1 = fake.
- **Max length:** 512 tokens. Longer documents keep the first 382 and the last
  128 tokens (head + tail), plus the two special tokens.
- **Headline dropout:** during training only, documents with a title and a body
  of at least 50 words are shown **without the headline** with probability 0.4.
  This counters the headline-style shortcut found in ISOT. Validation and
  evaluation always use the full text.
- **Batching:** dynamic padding with length-grouped batches, so short headlines
  are not padded to 512.

## Optimisation (both models)

- Effective batch size 32: the largest micro-batch that fits the GPU (16, 8 or
  4, probed automatically) × gradient accumulation.
- AdamW, weight decay 0.01, linear schedule, 6% warmup, fp16 mixed precision,
  seed `20261017`.
- At most 4 epochs. Validation runs twice per epoch. **Early stopping** after 2
  evaluations (one epoch) without improvement, and the best checkpoint is kept.
- **Checkpoint-selection metric:** mean macro-F1 across the *training* datasets'
  validation splits. During training this uses up to 1,500 validation items per
  dataset, for speed; the final evaluation uses the full splits. The never-seen
  datasets are **not** used for selection, so their scores stay clean.

## Data per stage

| Stage | Training examples | Composition |
|---|---|---|
| Smoke | 500 per model, 40 steps | Same mix as screening |
| Screening, all datasets (S1, S3) | 12,000 fixed | ISOT 3,500 · IFND 3,500 · BharatGather 3,000 · LIAR 2,000 |
| Screening, BharatGather held out (S2, S4) | 12,000 fixed | ISOT 5,000 · IFND 5,000 · LIAR 2,000 |
| Winner W1 (ModernBERT, 01w) | 4 blocks × 26,892, **each block freshly drawn** from the 74,830 pool (107,568 rows, 54,227 unique) | per block: ISOT 10,000 · IFND 10,000 · BharatGather 3,554 · LIAR 3,338 (quota 4,000 each, capped by the smaller class); early stopping kept the step-1,260 checkpoint |
| Leave-one-out L1 / L2 (01w) | 11,892 fixed, up to 4 epochs | L1 without ISOT: IFND 5,000 · BharatGather 3,554 · LIAR 3,338; L2 without IFND: ISOT 5,000 · BharatGather 3,554 · LIAR 3,338 |

Every training sample is **50/50 real/fake within each dataset**, which
replaces class weights.

## Evaluation sets (validation only; test is untouched until notebook 02)

| Set | Used for | Size |
|---|---|---|
| Validation of the training datasets | checkpoint selection, in-dataset score | ISOT 3,808 · IFND 4,464 · BharatGather 410 |
| Indian Fake News, non-fact-check (train + validation splits) | never-seen dataset, every run | 1,195 |
| Indian Fake News, fact-check slice | reported separately | 676 |
| BharatGather (train + validation), S2/S4 only | never-seen dataset | 4,207 |

The metrics reported for every set are: macro-F1, accuracy, per-class
precision/recall/F1, Fake recall, false-positive and false-negative rates,
ROC-AUC, Brier score, ECE (10 bins) and the confusion matrix.

## Screening runs and winner scorecard

The runs execute in this order: S1 DeBERTa (all), S3 ModernBERT (all),
S2 DeBERTa (BharatGather held out), S4 ModernBERT (BharatGather held out).

| Weight | Metric (per model, over its runs) |
|---|---|
| 35% | Macro-F1 on never-seen datasets (mean of: Indian Fake News in both runs, BharatGather in the held-out run) |
| 15% | In-dataset validation macro-F1 (all-datasets run) |
| 20% | Fake recall on never-seen datasets |
| 10% | 1 − false-positive rate on never-seen datasets |
| 10% | 1 − shortcut gap (in-dataset minus never-seen macro-F1, floored at 0) |
| 10% | 1 − mean Brier score (calibration) |

Confusion matrices, ROC-AUC and speed are reported alongside the scorecard.
Speed only breaks a near-tie (scores within 0.01).

## Implementation fixes applied during screening

- **In-order evaluation:** `OrderedEvalTrainer` uses a sequential sampler for
  evaluation and prediction, because `group_by_length=True` otherwise also
  shuffles evaluation batches in transformers 4.57. `check_alignment` aborts a
  run if the returned labels ever differ from the expected order.
- **Loss averaging:** `trainer.model_accepts_loss_kwargs = False` for all
  models, so the loss is always averaged over gradient-accumulation steps.
  Without it, ModernBERT's loss and gradients were about 4× too large.
- **Kaggle:** notebook `01k` runs the same code with Kaggle paths, one GPU
  (`CUDA_VISIBLE_DEVICES=0`) and checkpoints in `/kaggle/temp`.

## Checkpoints and resuming

Each Colab run writes to `models/runs/<run>/` on Drive (Kaggle runs: the same
layout under `/kaggle/working/runs/`, with checkpoints in `/kaggle/temp`):

- `run_config.json`
- `checkpoints/`, saved at every evaluation, with at most 2 kept including the best
- `best/`
- `metrics.json`, `log.md` and `predictions_*.parquet`
- a `DONE` marker

When the notebook is run again, finished runs are skipped and an unfinished
run resumes from its latest checkpoint. When a run finishes, `checkpoints/` is
deleted and only `best/` (the weights and tokenizer) is kept.
