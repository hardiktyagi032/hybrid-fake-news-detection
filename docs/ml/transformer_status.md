# Transformer workstream: status and handoff (13 December 2026, evening)

Read this first in any new session. The decisions are in
`docs/decisions/0005-transformer-data-preparation.md`, the data details in
`docs/ml/transformer_data_audit.md`, the approved settings in
`docs/ml/transformer_training_config.md`, and the Colab/Drive workflow in
`docs/ml/transformer_workflow.md`.

## Done

| Step | Result |
|---|---|
| Data preparation | Hardik's splits reproduced exactly (all 10 raw files hash-identical, all split counts match) |
| `tf-clean-1.1` dataset | 74,830 train / 8,682 validation for the training datasets (ISOT, IFND, BharatGather, LIAR endpoints). Fact-check write-ups are removed from train/validation and kept as a test slice. English only. Indian Fake News is evaluation-only |
| Tokenizers | DeBERTa-v3 and ModernBERT saved to Drive `models/tokenizers/` |
| Notebook 01 smoke test | Passed for both models: memory, resume from checkpoint, finite loss |
| Screening v1 (11 Dec) | **Invalid.** `group_by_length=True` also shuffled evaluation batches in transformers 4.57, so metrics compared predictions with the wrong labels. Fixed: `OrderedEvalTrainer` plus a `check_alignment` safety check |
| ModernBERT loss scaling | ModernBERT's loss and gradients were about 4× too large under gradient accumulation (`model_accepts_loss_kwargs`). Fixed: `trainer.model_accepts_loss_kwargs = False`. ModernBERT runs repeated as v3 on Kaggle |
| Screening complete | S1/S2 v2 DeBERTa (Colab), S3/S4 v3 ModernBERT (Kaggle). Full report: `docs/ml/transformer_screening_results.md` |
| **Winner: ModernBERT-base** | ADR 0006 (13 Dec). Tied with DeBERTa on every valid criterion; about 1.7× faster; long context. Indian Fake News excluded from selection (label-definition conflict) |
| **Final training (01w, 13 Dec)** | W1 on Kaggle: in-domain validation macro-F1 **0.982**, AUC 0.997, FPR 1.1%, Brier 0.013. Early stopping kept the step-1,260 checkpoint (about 1.5 of 4 blocks). Weights in the Kaggle output of 01w version 1 (`runs/W1_modernbert_full/best/`). Report: `docs/ml/transformer_final_training_results.md` |
| Leave-one-dataset-out (01w) | Never-seen ISOT: macro-F1 0.50, AUC 0.80 (calls almost all real). Never-seen IFND: macro-F1 0.43, AUC 0.68 (calls most fake). Classical models: about 0.54 macro-F1 |
| **Final evaluation (02, 13 Dec)** | Test macro-F1 **0.980** (95% CI 0.977–0.983) on trained datasets; better than classical on ISOT/IFND/BharatGather. Fact-check slice 0.918. Temperature 1.064, threshold 0.40. Never-seen: no threshold fixes it (needed thresholds 0.05 vs 0.95). 2026 claims 9/10 detected, 0 false alarms (20 items; style match likely). Deployable `model/` package and fusion scores in the 02 Kaggle output. Report: `docs/ml/transformer_final_evaluation.md` |

## Key findings from screening

- In-dataset (validation): macro-F1 about 0.97, AUC 0.995, Brier about 0.02 for both models.
- Never-seen BharatGather: AUC about 0.50 for both models. No transferable signal; confidently wrong (Brier about 0.42).
- Never-seen Indian Fake News: inverted (AUC 0.05–0.62). Its labels call debunking articles "fake". Diagnostic only.
- Final training confirmed it on two large datasets: never-seen hard predictions fail in opposite directions, but AUC 0.68–0.80 shows a ranking signal that a calibrated probability can pass to fusion.
- Conclusion: the limit is in the data, not the architecture. The transformer is a down-weighted style signal in fusion; RAG + NLI must carry verification for unfamiliar sources.

## Next step

The transformer workstream is complete. Remaining: the owner pushes
`repo_changes/` (`PUSH_INSTRUCTIONS.md`). Inputs for later stages: the fusion
layer (XGBoost) uses `scores/transformer_scores_{validation,test}.parquet`
(`prob_cal`, keyed by `uid`); the backend uses `model/` with `inference.py`
(download from the notebook 02 Kaggle output when needed, about 600 MB).

## Compute: Kaggle

The Colab free GPU allowance is exhausted (about 48 h wait). Decision
(12 Dec): continue on **Kaggle Notebooks** (about 30 GPU h/week, background
"Save & Run All", 12 h sessions).

- **Setup (owner, once):** phone verification; a private Kaggle dataset
  `fakenews-transformer-data` containing the folders `tf-clean-1.1/` and
  `tokenizers/` from Drive; Internet On and GPU T4 ×2 in the notebook settings.
- **Loop:** Claude writes or adapts the notebook (sent as a file) → the owner
  imports it into Kaggle (File → Import notebook) → quick interactive check →
  Save Version → Save & Run All → the owner downloads the output zip and
  attaches it to the chat, with a backup copy in Drive `reports/`. Errors: paste
  the last lines of the version log.
- **Kaggle notebook:** `notebooks/01k_transformer_train_kaggle.ipynb` finds the
  dataset under `/kaggle/input/` automatically, writes outputs to
  `/kaggle/working/`, keeps checkpoints in `/kaggle/temp/`, and uses one of the
  two T4 GPUs so batch sizes match Colab. Stop interactive sessions after the
  quick check, because they count against the weekly GPU quota.

## Ground rules (from the owner)

- Audit before training. No training without explicit approval.
- Do not change finalised decisions without discussing them.
- Document decisions as ADRs. Files for the repo go to the Drive `repo_changes/`
  mirror and are pushed later by the owner (`PUSH_INSTRUCTIONS.md`).
- Test split untouched until notebook 02.
- Keep iterations fast. Target: finish the transformer workstream within about 2 days.
