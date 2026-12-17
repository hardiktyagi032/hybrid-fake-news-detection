# ADR 0006: ModernBERT-base as the transformer classifier

## Status

Accepted by the project owner on 13 December 2026.

## Context

Screening (`docs/ml/transformer_screening_results.md`) compared DeBERTa-v3-base
and ModernBERT-base under identical settings (12,000 balanced training
examples, 512 tokens, early stopping), using four runs. Two fixes were needed
before the comparison was valid: in-order evaluation (screening v1 was
invalid) and correct loss averaging for ModernBERT (its v2 runs were unfair).

Valid results:

- **Datasets seen in training:** macro-F1 0.970 vs 0.970 (all datasets) and
  0.976 vs 0.977 (BharatGather held out), ROC-AUC 0.995 for both, Brier about
  0.02 for both. **Tied.**
- **BharatGather never seen:** ROC-AUC 0.497 (DeBERTa) vs 0.501 (ModernBERT).
  **Both at chance level, tied.**
- **Indian Fake News never seen:** inverted and unstable (AUC 0.05–0.62 across
  runs). Caused by the label-definition conflict documented as finding F4 in
  the data audit before screening: the dataset labels debunking articles as
  fake.
- **Efficiency:** ModernBERT is about 1.7× faster per training step (0.45 vs
  0.79 s) and faster at inference, with about 149M vs 184M parameters.

The pre-agreed scorecard gave DeBERTa 0.493 vs ModernBERT 0.380. Almost all of
that difference comes from the Indian Fake News components.

## Decision

1. **ModernBERT-base is the transformer classifier** for the full training run
   and the later evaluation.
2. **Indian Fake News is excluded from model selection** and kept only as a
   diagnostic set, because its labels follow a different definition of "fake"
   (debunking article = fake) from the training data (debunking article =
   genuine journalism).
3. **This deviates from the pre-agreed scorecard.** The deviation is justified
   because the reason (finding F4) was identified and documented before the
   screening results existed, and the scorecard did not anticipate an invalid
   never-seen benchmark. On every valid criterion the models are tied, so the
   tie is broken on practical grounds, as the training configuration allowed
   for near-ties.

### Why ModernBERT, given a tie

- **Speed:** about 1.7× faster training and inference. This shortens every
  later experiment and lowers latency in the web application.
- **Long context:** up to 8,192 tokens vs 512. About 37% of ISOT and 53% of
  Indian Fake News articles exceed 512 tokens, so ModernBERT leaves room to
  read whole articles if that is tested later.
- **More recent and larger pretraining data** (about 2T tokens including recent
  web text), which matters for news vocabulary.
- **Equal quality** on in-dataset accuracy, calibration and the valid
  never-seen test.

## Consequences

- The model is **very accurate on content resembling its training sources**
  (macro-F1 about 0.97) but **performs at chance level and is overconfident on
  unseen sources** (AUC about 0.50, Brier above 0.25). Reports must state both
  figures. In-dataset accuracy must not be presented as system accuracy.
- In the fusion layer, the transformer output is a **down-weighted, calibrated
  style signal**. Decisions about unfamiliar sources rely on evidence
  retrieval and NLI.
- Improving generalisation would need training data with one consistent
  meaning of "fake" and more source diversity. That is outside this run and
  is listed as future work.
- The DeBERTa screening models (S1/S2 v2) remain on Drive for reference.

## Addendum (13 December 2026): final training results

The final ModernBERT run (notebook 01w, `docs/ml/transformer_final_training_results.md`)
confirms this decision without changing it:

- In-domain validation macro-F1 0.982 (screening 0.977), Brier 0.013.
  Early stopping kept the checkpoint after about 1.5 of the 4 planned blocks.
- Leave-one-dataset-out: never-seen ISOT macro-F1 0.50 / AUC 0.80, never-seen
  IFND macro-F1 0.43 / AUC 0.68. Hard predictions fail on unfamiliar sources
  (in opposite directions), but the ranking signal is above chance. This
  supports passing a **calibrated probability**, not a label, to the fusion
  layer, as stated above.
