# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (the public API is the contract from v1.0).

## [0.1.0] - unreleased

First release.

### Added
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
- Fine-tune loop: `lattice finetune-export` (Laya training format + holdout) and `lattice finetune`.
- Examples with synthetic labelled data (`examples/reviews`, `examples/feedback`) and a FastAPI
  real-time example; `AGENTS.md` for coding agents; M0 spike script; CI with a fake backend and a
  scheduled real-model smoke test.
