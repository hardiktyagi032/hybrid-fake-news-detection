# Transformer screening: DeBERTa-v3 vs ModernBERT

Screening date: 11–12 December 2026. Configuration:
`docs/ml/transformer_training_config.md`. Data: `tf-clean-1.1`. All numbers are on
**validation data only**. The test split has not been used. Decision: ADR 0006
(ModernBERT).

## 1. What was run

| Run | Model | Training data (12,000 examples, 50/50 per dataset) | Never-seen evaluation | Where |
|---|---|---|---|---|
| S1 (v2) | DeBERTa-v3-base | ISOT, IFND, BharatGather, LIAR | Indian Fake News | Colab T4 |
| S2 (v2) | DeBERTa-v3-base | ISOT, IFND, LIAR (BharatGather held out) | Indian Fake News, BharatGather | Colab T4 |
| S3 (v3) | ModernBERT-base | ISOT, IFND, BharatGather, LIAR | Indian Fake News | Kaggle T4 |
| S4 (v3) | ModernBERT-base | ISOT, IFND, LIAR (BharatGather held out) | Indian Fake News, BharatGather | Kaggle T4 |

The settings were identical for both models except the peak learning rate
(DeBERTa 2e-5, ModernBERT 5e-5): 512 tokens (head 382 + tail 128), headline
dropout 0.4, effective batch 32, at most 4 epochs, early stopping on
in-dataset validation macro-F1.

## 2. Problems found and fixed during screening

| Problem | Effect | Fix |
|---|---|---|
| **Misaligned evaluation (screening v1, 11 Dec).** With `group_by_length=True`, transformers 4.57 also length-groups and shuffles *evaluation* batches. Predictions were compared with the wrong labels | All v1 metrics invalid (about 0.5 while validation loss was 0.07). Early stopping and checkpoint selection were effectively random | `OrderedEvalTrainer` forces sequential evaluation. `check_alignment` stops the run if the returned labels ever differ from the expected order. All runs repeated (v2) |
| **ModernBERT loss scaling.** ModernBERT's `forward()` accepts `**kwargs`, so the Trainer skips dividing the loss by the gradient-accumulation steps, but ModernBERT's classification loss does not normalise itself | ModernBERT's loss and gradients were about 4× too large (logged loss about 2.2 instead of 0.69). The S3/S4 v2 comparison was unfair | `trainer.model_accepts_loss_kwargs = False`. ModernBERT runs repeated (v3) on Kaggle. DeBERTa was unaffected (accumulation 2, standard path) |
| Colab free GPU allowance exhausted | — | Moved to Kaggle (notebook `01k_transformer_train_kaggle.ipynb`) |

## 3. How to read the metrics

- **Macro-F1:** the average of the F1 for *real* and the F1 for *fake*, with
  equal weight. About 0.95+ means both classes are recognised almost
  perfectly. **About 0.5 is coin-flip level.** 0.33–0.45 usually means "the same
  answer for everything". Below 0.3 means systematically wrong.
- **Fake recall:** the share of fake items caught. **False-positive rate
  (FPR):** the share of real items wrongly flagged as fake.
- **ROC-AUC:** the probability that a random fake item scores higher than a
  random real one. It does not depend on the threshold. **1.0 = perfect, 0.5 =
  no signal, 0.0 = inverted.**
- **Brier score:** the error of the predicted probabilities. 0 is perfect. Always
  answering "50%" scores 0.25. **Above 0.25 means confidently wrong.**

## 4. Results

### 4.1 Datasets seen in training (validation)

| | S1 DeBERTa | S3 ModernBERT | S2 DeBERTa | S4 ModernBERT |
|---|---:|---:|---:|---:|
| Macro-F1 | 0.970 | 0.970 | 0.976 | 0.977 |
| ISOT / IFND / BharatGather macro-F1 | 0.998 / 0.926 / 0.953 | 0.999 / 0.922 / 0.963 | 1.000 / 0.937 / — | 0.997 / 0.937 / — |
| Fake recall | 0.975 | 0.973 | 0.987 | 0.952 |
| False-positive rate | 0.026 | 0.025 | 0.023 | 0.007 |
| ROC-AUC | 0.995 | 0.995 | 0.996 | 0.995 |
| Brier | 0.021 | 0.022 | 0.017 | 0.016 |
| Errors / items | 221 / 8,682 | 225 / 8,682 | 168 / 8,272 | 160 / 8,272 |

Both models are near perfect and well calibrated **on the sources they were
trained on**. The difference between them is within noise.

### 4.2 BharatGather, never seen (S2 vs S4): the valid generalisation test

| | Macro-F1 | ROC-AUC | Fake recall | FPR | Brier |
|---|---:|---:|---:|---:|---:|
| DeBERTa (S2) | 0.505 | **0.497** | 0.503 | 0.493 | 0.439 |
| ModernBERT (S4) | 0.419 | **0.501** | 0.164 | 0.239 | 0.415 |

**AUC ≈ 0.50 for both models: no transferable signal.** On a source not seen in
training, their scores are unrelated to the truth. The threshold metrics
differ only in how each model's essentially random outputs fall around 0.5:
DeBERTa splits about 50/50, ModernBERT leans "real". Brier above 0.25 means
both are **confidently wrong** on unfamiliar sources. For comparison, Hardik's
classical models reached about 0.54 macro-F1 in their dataset-held-out test.

### 4.3 Indian Fake News, never seen: excluded as a benchmark

| | S1 DeBERTa | S2 DeBERTa | S3 ModernBERT | S4 ModernBERT |
|---|---:|---:|---:|---:|
| Macro-F1 (non-fact-check items) | 0.216 | 0.345 | 0.204 | 0.109 |
| ROC-AUC | 0.62 | 0.15 | **0.05** | 0.07 |

AUCs far below 0.5, which vary strongly between runs of the same model, show
an **inverted and unstable ranking**. Indian Fake News labels **debunking
articles** ("a video … is viral with false claims") as *fake*. In the training
data's convention, such articles are genuine journalism. This is label
conflict F4 from the data audit; the fact-check rule caught only part of
these items. The dataset therefore measures a **difference in label
definitions, not detection ability**. It is kept only as a diagnostic and
excluded from model selection (ADR 0006).

### 4.4 Pre-agreed scorecard (as specified)

| Component (weight) | DeBERTa | ModernBERT |
|---|---:|---:|
| Never-seen macro-F1 (35%) | 0.355 | 0.244 |
| In-dataset macro-F1 (15%) | 0.959 | 0.961 |
| Never-seen fake recall (20%) | 0.382 | 0.095 |
| 1 − never-seen FPR (10%) | 0.509 | 0.579 |
| 1 − shortcut gap (10%) | 0.396 | 0.283 |
| 1 − mean Brier (10%) | 0.581 | 0.455 |
| **Weighted score** | **0.493** | **0.380** |

DeBERTa's lead comes almost entirely from the Indian Fake News components
(section 4.3). On the valid evidence (in-dataset performance, calibration,
BharatGather AUC) the models are **tied**.

### 4.5 Efficiency (same T4 GPU, 512 tokens, effective batch 32)

| | DeBERTa-v3-base | ModernBERT-base |
|---|---:|---:|
| Seconds per optimiser step | 0.79 | **0.45** (about 1.7× faster) |
| Validation throughput (documents/s) | about 110 | about 145–170 |
| Parameters | about 184M | about 149M |
| Usable context | 512 tokens | up to 8,192 tokens |

## 5. Conclusions

1. **Both models learn each dataset's style and label convention almost
   perfectly (macro-F1 about 0.97), but learn nothing that transfers to a new
   source (AUC about 0.50).** The gap between in-dataset and never-seen
   performance is the shortcut effect predicted by the data audit.
2. **The limitation lies in the data, not the architecture.** Two very
   different models hit the same wall. Improving generalisation requires
   training data with one consistent meaning of "fake" and more source
   diversity, not a different encoder.
3. **About 0.97 must not be reported as system accuracy.** On news from unseen
   sources, the classifier performs at chance level and is overconfident.
4. **Role in the hybrid system:** the transformer is a style or pattern signal
   for content resembling its training sources. In fusion it must be
   down-weighted and calibrated. Evidence-based verification (RAG + NLI) has
   to carry decisions about unfamiliar sources.
5. **Winner: ModernBERT.** The models are tied on every valid criterion, and
   ModernBERT is about 1.7× faster to train and run, supports long documents
   and has more recent pretraining data. See ADR 0006 for the reasoning and
   the deviation from the scorecard.

## 6. Artifacts

- Drive `models/runs/S1_deberta_all_v2/`, `S2_deberta_noBG_v2/`: metrics,
  predictions, best weights (Colab)
- Drive `reports/results_01k.zip`: S3/S4 v3 metrics, predictions and logs (Kaggle)
- Logs: Drive `reports/01_log.md` (Colab), `results_01k.zip → reports/01k_log.md` (Kaggle)
- Invalid runs (not to be used): `S1_deberta_all`, `S3_modernbert_all`,
  `S2_deberta_noBG`, `S4_modernbert_noBG` (screening v1), and the ModernBERT v2
  runs `S3_modernbert_all_v2`, `S4_modernbert_noBG_v2`
