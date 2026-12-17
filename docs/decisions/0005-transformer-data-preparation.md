# ADR 0005: Transformer data preparation and workflow

## Status

Accepted for D1–D9 (10–11 December 2026). The training configuration was
approved on 11 December 2026 (`docs/ml/transformer_training_config.md`); the
model choice is recorded in ADR 0006.

## Context

The transformer workstream fine-tunes DeBERTa-v3-base and ModernBERT-base as
Fake/Real article classifiers and compares them with the classical TF-IDF models.
The project handoff (`docs/handoff.md`) proposed a 70/15/15 split and reuse of
the cleaned dataset. When we checked the repository and the data, we found three
things the handoff did not account for:

- Leakage-checked splits already exist (`docs/data/dataset_preparation_report.md`).
- Publisher shortcuts were already identified for the classical models
  (`docs/ml/robustness_audit.md`).
- Colab's current library versions break the DeBERTa-v3 tokenizer.

## Decisions

### D1 — Reuse the existing prepared splits

Use the splits produced by `scripts/prepare_datasets.py` (about 80/10/10,
duplicate-cluster aware, fixed seed `20261017`), not a new 70/15/15 split.
Transformer and classical models are then scored on the same test records. The
2026-12-10 rerun reproduced every split count in the preparation report
exactly. All 10 raw archives were hash-identical to the recorded ones.

### D2 — Training data

| Dataset | Use | Reason |
|---|---|---|
| ISOT, IFND, BharatGather, Indian Fake News | train / validation / test | Verified binary labels |
| LIAR `true` → real, `false` and `pants-fire` → fake | train only | Same mapping as the classical v2 models; short claims add claim-style text |
| FRI | excluded | All "fake" rows are lowercase fact-check articles and all digits were stripped. A transformer would learn casing, not content |
| BharatFakeNewsKosh | excluded | Label meaning not verified; 266 texts overlap IFND with conflicting labels |
| BS Detector | excluded from classification | No article-level labels; kept for the source-credibility module |

The number of training examples per dataset (caps, weights) is decided in the
training configuration.

### D3 — Transformer-specific cleaning (`tf-clean-1.0`)

Transformers read case, punctuation and context, so the cleaning **removes**
source-revealing text. It does not substitute placeholders, because a
placeholder that appears in one class is itself a shortcut. The following are
removed: URLs and `pic.twitter.com` links, wire datelines and `(Reuters)`-style
tags, Reuters `(Reporting by …)` footers, image and photo credits, embedded-tweet
signatures, and the names of outlets and fact-checking organisations. Handles
become `@user`. Case, punctuation, numbers and named entities are kept.

Two text variants are stored:

- `text`: cleaned
- `text_noframing`: cleaned, with fact-check framing phrases ("fact check",
  "fake news", "misinformation", …) also removed

Output: `data/transformer/tf-clean-1.0/{train,validation,test}.parquet` plus
`dataset_config.json` with row counts and SHA-256 hashes, on the project Google
Drive. It is not committed to Git.

### D4 — Pinned environment

- `transformers>=4.48,<5` (4.57.6 in the audit run). transformers 5.x loads
  the SentencePiece-only DeBERTa-v3 tokenizer through a wrong (tiktoken) path
  and crashes.
- The DeBERTa-v3 fast tokenizer is converted once, using the protobuf definition
  bundled with transformers, because Colab's protobuf is older than the one
  sentencepiece 0.2.3 expects. Both tokenizers are saved to
  `models/tokenizers/{deberta_v3_base,modernbert_base}` on Drive, and all later
  notebooks load them from there.

### D5 — Workflow

Training runs on Google Colab (free tier). Notebooks, data, models and reports
live on Google Drive. Three notebooks pass work to each other only through Drive
files:

- `00` prepare and audit
- `01` train, using train and validation only
- `02` evaluate, the only notebook that reads test

Files meant for the repository are kept in a Drive mirror (`repo_changes/`) and
pushed together, because the Claude GitHub App is not installed on the repository
owner's account. Details are in `docs/ml/transformer_workflow.md`.

### D6 — Scope boundaries

This workstream does not change Hardik's classical models (LR / Linear SVM /
RF) or their artifacts. XGBoost is reserved for the later fusion layer, not for
the classical comparison.

### D7 — `tf-clean-1.1` and fact-check handling

`tf-clean-1.1` supersedes `tf-clean-1.0`. It adds removal of the capitalised
dateline city before a wire tag, and repairs garbled characters. Fact-check
write-ups, flagged by a rule over the title and first 40 words, are removed
from train and validation in every dataset. Fact-check test items are kept as a
separate `factcheck_slice` and reported apart from the main score. The reason:
IFND and Indian Fake News label fact-check write-ups as fake, while
BharatGather labels debunking write-ups as real. Training on both teaches
contradictory labels.

### D8 — Indian Fake News is evaluation-only

44% of its fake training items are flagged by the fact-check rule, and 85%
contain fact-check wording, so too few clean fake items remain to train on. All its splits serve as a
never-seen dataset for every run.

### D9 — English only

Only English, Latin-script documents are used (691 dropped). Multilingual
support needs labelled data and a different model. See section 7 of
`docs/ml/transformer_data_audit.md`.

## Consequences

- Transformer results can be compared directly with the classical results on
  identical test records.
- The audit shows that cleaning removes surface artifacts, but the datasets
  remain separable by style and by the way their labels were defined. In-dataset
  scores will therefore overstate real-world ability. Leave-one-dataset-out and
  2026-claim evaluations are the honest measures (see the audit document).
- The prepared data, the transformer dataset and the tokenizers are reproducible
  from the notebooks, but they are stored on Drive rather than in Git.
