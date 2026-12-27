# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (the public API is the contract from v1.0).

## [Unreleased]

### Added
- Automatic labelling with Claude, so nobody labels by hand:
  - `lattice label --auto` labels the graded sample; `lattice improve --auto` labels the training rows
    and carries on training.
  - Rows go to Anthropic's Messages API in batches of 20 (4 in parallel), with a JSON schema built from
    the spec, so every answer is an allowed value or `unsure`.
  - Labels are saved as each batch arrives, so a rerun resumes; it reports tokens and an estimated cost.
  - Default model `claude-opus-5-6`, changed with `--model` or `LATTICE_LABEL_MODEL`. A batch the model
    declines is re-run on a server-side fallback model where the model supports it.
  - New optional extra `[auto]` (the `anthropic` SDK). Python API: `lattice.autolabel.auto_label`.

### Fixed
- `lattice label --redo` keeps the old labels as `*.old.jsonl` instead of mixing them with the new
  sample.

## [0.1.0] - 2026-12-26

First release.

### Added
- Projects and everyday commands: `lattice init <file>` writes `lattice.yaml` (data file, text and id
  columns guessed from the data, context columns, spec), so commands need no file names or column
  flags and work from any subfolder. `lattice status` shows each step's state and the next command.
  `label` picks the graded set (or `--training` rows, kept apart from it) and says how to label them;
  `check` lints, previews and calibrates; `results` summarises or filters with `--where`; `improve`
  runs the fine-tune loop (pick and label training rows, export, train, re-measure on the graded set,
  before/after table, switch to the new model only if it is better; without a GPU it stops with a time
  estimate and the Colab link, `--cpu` trains anyway with memory-safe settings). Every file has a fixed
  place in the project; each spec has its own `<spec>.calibration.json`. Help lists these first.
- The step-by-step commands take their defaults from the project when files are left out. Column
  errors suggest the closest name ("did you mean 'review'?"); a missing file outside a project points to
  `lattice init`; `run` refuses a calibration made for older questions and says to run `lattice check`.
- Attribute spec (YAML): `yes_no`, `choice`, `scale` attributes; hints and examples; `derived`
  rules with a safe expression language; context fields; long-text policy; backend settings.
- `lattice validate`: lint rules for question framing (one fact, observable not inferential,
  statement form, option keys, escape option, option count, token budget, grounding, spec size),
  plus a runtime estimate.
- Data loading for CSV, TSV, XLSX, JSONL, TXT and Parquet; HTML/whitespace cleaning; exact-duplicate
  dedup; `lattice profile` (lengths, context overflow, language mix incl. Hinglish, duplicates, sample).
- In-process Laya backend (`laya==0.6.0`): yes/no as a two-option `true`/`false` `choice` with the
  statement as the `true` option (never `noul`; chosen in the M0 spike), pinned
  reviewed checkpoint revisions, encoder checkpoints only (vega lane off), batched `predict_batch`,
  long-context and chunk + aggregate policies, custom/fine-tuned checkpoints.
- `Tagger` with `tag()`, `tag_many()`, `preview()`, `tag_file()`; thread-safe model calls.
- Calibration: stratified teacher sampling (with optional oversampling of predicted "yes"), label
  prompt export, label import (JSONL or filled CSV/XLSX), per-question temperature fit, threshold
  selection, accuracy / macro-F1 / ECE / coverage / balanced accuracy, trusted / weak / failing statuses
  (balanced accuracy added after M0 showed rare-"yes" questions passing by always answering "no"),
  disagreements report.
- M0 spike results in `docs/m0-spike.md`: zero-shot Laya is NO-GO on the example specs (1–3 of 8
  questions trusted); CPU speed is about 1 s per text for 8 questions. Runtime estimates in
  `lattice validate` use these measured numbers.
- Resumable batch runs with atomic checkpoints, progress bar with ETA, run manifest, a gate that
  refuses failing questions unless `--force`.
- `lattice summary` and `lattice filter`; `--json` on every command that prints results.
- `lattice frame` with `feedback`, `reviews` and `custom` templates and an LLM framing prompt.
- Fine-tune loop: `lattice finetune-export` (Laya training format, a random or fixed `--holdout-from`
  holdout, training rows whose text duplicates a holdout text dropped whatever their context fields,
  warnings for questions with < 20 "yes" rows) and `lattice finetune` (`--eval` for Laya's before/after report on the holdout,
  `--micro-batch`, `--grad-accum`, `--checkpoint-ref`; removes Laya's per-epoch copy).
- `lattice teacher-sample --exclude` (draw training rows that leave out the graded rows and their texts),
  `--pool` and `--rare-share`; `docs/preparing-your-data.md`.
- `notebooks/finetune_gpu.ipynb`: the fine-tune loop on a free Colab or Kaggle GPU, with a
  before/after comparison per question and a downloadable bundle or Hub upload.
- A spec's `backend.checkpoint` starting with `./` or `../` resolves against the spec file's folder,
  so a fine-tuned spec, its calibration and its checkpoint can move together.
- `examples/*/all_labels.jsonl`: labels for every example row, for the fine-tuning demo. First full run
  recorded in `docs/finetune-example-run.md` (pipeline check only: the example holdout reuses training
  sentences).
- Examples with synthetic labelled data (`examples/reviews`, `examples/feedback`) and a FastAPI
  real-time example; `AGENTS.md` for coding agents; M0 spike script; CI with a fake backend and a
  scheduled real-model smoke test.
