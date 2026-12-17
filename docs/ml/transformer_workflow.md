# Transformer workstream: workflow and reproduction

This page explains how the DeBERTa-v3 / ModernBERT work is run, where every file
lives, and how to reproduce it. Decisions are recorded in
`docs/decisions/0005-transformer-data-preparation.md`.

## Where things live

Notebooks run on **Google Colab**. Data, models and results are stored on the
owner's **Google Drive**. Only code and documentation go into Git.

```
MyDrive/hybrid-fake-news-detection/
├── notebooks/        Colab notebooks (working copies)
├── data/
│   ├── raw/_archives/          the 10 raw dataset files (hash-checked)
│   ├── processed/, interim/    output of scripts/prepare_datasets.py
│   └── transformer/tf-clean-1.1/   transformer-ready parquet + dataset_config.json
├── models/
│   └── tokenizers/   saved DeBERTa-v3 and ModernBERT tokenizers
│                     (training checkpoints will also go under models/)
├── reports/          logs, results JSON and audit/evaluation reports
└── repo_changes/     files destined for this repository, at their repo paths
```

## The notebooks

| Notebook | Job | Runtime | Reads | Writes |
|---|---|---|---|---|
| `00_transformer_data_prep` | First cleaning (v1.0), shortcut probes, language and token-length audit; saves the tokenizers | CPU | `data/processed` | `data/transformer/tf-clean-1.0`, `models/tokenizers`, `reports/00_*` |
| `00b_transformer_dataset_v1_1` | Final dataset v1.1: cleaning fixes, fact-check flagging, English-only filter, separate title/body | CPU | `data/processed` | `data/transformer/tf-clean-1.1`, `reports/00b_*` |
| `01_transformer_train` | Smoke test and screening runs (DeBERTa S1/S2 v2); best checkpoint selected on **validation** | Colab T4 | `tf-clean-1.1`, tokenizers | `models/runs/<run>/`, `reports/01_*` |
| `01k_transformer_train_kaggle` | The same code on Kaggle (ModernBERT screening S3/S4 v3) | Kaggle T4 | Kaggle dataset `fakenews-transformer-data` | version output, `results_01k.zip` |
| `01w_modernbert_winner_kaggle` | Final ModernBERT model W1 plus leave-one-dataset-out checks L1 (no ISOT) and L2 (no IFND) | Kaggle T4 | Kaggle dataset | version output (W1 weights), `results_01w.zip` |
| `02_transformer_final_eval_kaggle` | Scores the **test** split once; calibration; comparison with the classical models; never-seen, fact-check and 2026-claim checks; packages the model | Kaggle T4 | Kaggle dataset + 01w output | version output (`model/`, `scores/`), `results_02.zip` |

Notebooks never pass variables between each other, only files (on Drive for
Colab; dataset and notebook-output inputs on Kaggle). Each session is a fresh
machine that is wiped when it closes.

The test split is read only in notebook 02. Validation guides training
decisions, and test is the one-time final exam.

## How a run works

1. Open the notebook from Drive. Approve "Connect to Google Drive". Each session
   is a new machine, so this permission is requested every time.
2. **Runtime → Run all.**
3. Each step writes its progress to `reports/<nn>_log.md` as it goes, so a
   failure is recorded even if the notebook itself is not saved.
4. Afterwards: Ctrl+S, close the tab. Keep each notebook open in **one tab
   only**. Two tabs, or a file replaced on Drive while a tab is open, cause
   Colab's "updated remotely" save conflict.

Free Colab limits how many sessions can run at once. End old ones under
**Runtime → Manage sessions**.

## Environment notes

- `transformers>=4.48,<5` is installed at the top of every notebook.
  transformers 5.x fails to load the DeBERTa-v3 tokenizer.
- Load tokenizers from `models/tokenizers/…` on Drive, not from the Hugging Face
  hub, so that every notebook uses exactly the same tokenizer files. This also
  avoids a protobuf version conflict on Colab.
- Fixed seed: `20261017`, the same seed as the data preparation.

## Reproducing the prepared data from scratch

Notebooks `00` and `00b` expect `data/processed/` to already exist on Drive. To rebuild it from the raw sources:

1. Put the three Kaggle zips (ISOT, Indian Fake News, BharatFakeNewsKosh) in
   `data/raw/_archives/kaggle/`. Download the GitHub and Hugging Face sources
   as listed in `docs/data/dataset_preparation_report.md`.
2. Extract them to `data/raw/sources/` and run `scripts/prepare_datasets.py`
   followed by `scripts/validate_prepared_data.py`. This was done on
   2026-12-10: every split count matched the preparation report.

## Kaggle (from 12 December 2026)

The Colab free GPU allowance ran out during screening, so GPU work continues on
**Kaggle Notebooks** (about 30 GPU h/week, background runs).

1. **One-time setup:** phone verification; a private dataset
   `fakenews-transformer-data` containing `tf-clean-1.1` and `tokenizers`.
   Notebook 02 also attaches notebook 01w's output (Add Input → Notebook
   Output), which holds the final model.
2. **Per run:** import the notebook (File → Import Notebook). In the settings,
   choose GPU T4 x2, Internet On, and attach the dataset. Run All with
   `QUICK_TEST = True` (a few minutes, must end with "QUICK TEST PASSED"), then
   set `QUICK_TEST = False`, **stop the interactive session** and choose
   **Save Version → Save & Run All (Commit)**.
3. **Results:** download the version's output (a zip of metrics, predictions
   and logs), share it for analysis, and keep a copy in Drive `reports/`.
4. **Errors:** copy the last lines of the version's Logs tab. Fixes come as a
   replacement cell or a new notebook file, and are rerun as a new version.

## Getting this work into the repository

Files are written to `repo_changes/` on Drive at their repository paths. To
publish them, a collaborator copies that folder's contents into a checkout and
pushes to a feature branch:

```bash
git checkout -b feature/transformer
# copy docs/ and notebooks/ from repo_changes into the repository root
git add docs notebooks
git commit -m "Add transformer workstream: data prep, training, screening, final evaluation, ADRs 0005-0006"
git push -u origin feature/transformer
```

Then open a pull request for review. The full steps are in
`PUSH_INSTRUCTIONS.md` in the Drive folder. Data, tokenizers and model weights
stay on Drive and Kaggle and are never committed.
