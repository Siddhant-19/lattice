# AGENTS.md: using Lattice from a coding agent

This file is for coding agents (Claude Code and others) that drive Lattice on a user's behalf. It
covers the workflow, where you need the user's input, and how to write questions that work.
Human docs are in README.md (overview) and docs/guide.md (full reference).

## What Lattice does

It turns a text column (feedback, reviews, tickets) into attribute columns (`attr_<id>`: mostly
`yes` / `no` / `unsure`) by running a small local model, Laya, over every row. The model is weak out
of the box, so **every question is measured against labelled rows before the full run**.

## Setup

```bash
pip install "lattice-tags[laya] @ git+https://github.com/Siddhant-19/lattice"
lattice warmup            # downloads the model once (~650-810 MB from huggingface.co)
```

If the model cannot be downloaded (no network, sandbox), add `--backend fake` to try the workflow,
but **tell the user that the fake backend's answers are not real** and never deliver its output
as results.

Every command that prints results takes `--json`; prefer it when you parse output. Exit codes:
`0` ok, `1` `validate` found errors, `2` bad input or refused run (the message says why).

## The workflow

**Short form (a project).** `lattice init <file> --template reviews|feedback|custom` once, then
`lattice status --json`: its `next` field is the command to run. The everyday commands are `label`,
`check`, `run`, `results` and `improve`; they read settings from `lattice.yaml` and keep files in fixed
places (`labels/`, `results/`, `improve/`, `<spec>.calibration.json`). `lattice label --auto` and
`lattice improve --auto` label rows with Claude through Anthropic's API (needs `ant auth login` or
`ANTHROPIC_API_KEY`): **ASK** the user before using them, since the rows leave their machine.
Question wording is still an **ASK** point, as below. The steps below are the same flow with explicit commands, for when
you need control over each file.

Run these in order. Steps marked **ASK** need the user.

1. **Profile the data.**
   `lattice profile <file> --text-col <col> [--id-col <col>] --json`
   Note `recommended_language`, `recommended_long_text`, the duplicate count and the sample.
   If the text column is unclear, list the columns and **ASK**.

2. **Understand the use case.** **ASK** what the user wants to count, filter or decide. Pick the
   closest template: `feedback` (bugs, requests, one-off vs systemic), `reviews` (topics,
   complaints, recommendation) or `custom`.

3. **Frame the questions.**
   `lattice frame --use-case <t> --data <file> --text-col <col> --describe "<use case>" --out spec.yaml`
   This writes `spec.yaml` and `frame_prompt.md`. Read `frame_prompt.md`: it holds the rules, the
   spec format and a sample of the data. Edit `spec.yaml` yourself so it has 5–15 attributes that
   follow the rules below and fit the sample. Add the user's useful extra columns (rating,
   product, tier) to `context_fields`.

4. **Validate.** `lattice validate spec.yaml --data <file> --text-col <col> --json`
   Fix every error. Fix warnings unless you have a reason to keep them (say what it is). Show the
   user the final attribute list and the runtime estimate, and **ASK** them to approve it.

5. **Preview.** `lattice preview <file> spec.yaml --text-col <col> -n 20`
   Look for answers that are obviously wrong and rephrase those questions now.

6. **Label a teacher sample.**
   `lattice teacher-sample <file> spec.yaml --text-col <col> [--id-col <col>] -n 100 --pre-tag`
   This writes `teacher_sample.csv` and `label_prompt.md`. Either:
   - in a project, `lattice label --auto` labels it with Claude's API (the user's Anthropic account
     pays, and the rows are sent to Anthropic), or
   - the user labels the CSV by hand, or
   - you label it: follow `label_prompt.md` exactly and write `teacher_labels.jsonl`, one line per
     row: `{"id": "<id>", "labels": {"<attr>": "<allowed value>", ...}}`. Answer from what the
     text says, not from what is likely. Use `"unsure"` only when the text truly cannot be judged.
   **ASK** which they prefer if it isn't clear. Labelling sends these rows to an LLM; the full run does not.

7. **Calibrate.**
   `lattice calibrate <file> spec.yaml --labels teacher_labels.jsonl --text-col <col> [--id-col <col>] --json`
   Each question gets `trusted`, `weak` or `failing`. Read `disagreements.csv` for weak and
   failing questions: is the question vague, inferential, or are the labels wrong?

8. **Fix weak and failing questions.** For each one: rephrase it (see the rules below) and
   recalibrate, drop it, or replace an inferential question with observable signals plus a
   `derived` rule. A changed spec needs recalibrating: the calibration is tied to the spec hash.
   Bump the `spec:` version when you change questions. After one or two rounds, **ASK** the user
   whether to drop, keep (with `--force`, answers flagged for review), or fine-tune what still fails.
   Fine-tuning needs a GPU: point the user to `notebooks/finetune_gpu.ipynb` (Colab/Kaggle) rather than
   running `lattice finetune` on a CPU.

9. **Run.**
   `lattice run <file> spec.yaml --calibration calibration.json --text-col <col> [--id-col <col>]`
   It is resumable: if it is interrupted, rerun the same command. Never add `--force` without the
   user agreeing. On a large file, tell the user the estimate from step 4 before you start.

10. **Report.** `lattice summary <output> --json`, and answer the user's questions with
    `lattice filter <output> "<expression>" --json`, e.g. `"sizing_issue == 'yes' and rating >= 4"`.
    Report numbers together with each question's status and the `needs_review` share. Don't present
    `weak` or `unsure` answers as certain.

For real-time use in an app, load the same spec and calibration once with
`Tagger.from_spec(spec, calibration=...)` and call `tagger.tag(text, context={...})` per text
(see `examples/realtime_fastapi.py`).

## Rules for questions (enforced by `lattice validate`)

1. **One fact per question.** No "and/or". Split "is this a bug or a missing feature" into two.
2. **Observable, not inferential.** The model answers what the text *shows*. Don't write "Does this
   affect a wider set of customers?". Write `mentions_multiple_customers`,
   `describes_product_wide_behaviour` and `single_order_incident`, then add
   `derived: [{id: likely_systemic, rule: "(mentions_multiple_customers == 'yes' or describes_product_wide_behaviour == 'yes') and single_order_incident == 'no'"}]`.
3. **Write yes/no questions as a statement to verify:** "The review complains about the size or fit
   of the product." (not "Is there a sizing problem?").
4. **Self-explanatory option keys:** `sizing_issue`, `new_feature`; never `q1`, `opt_a`.
5. **Choice questions need an escape option:** `other` or `not_mentioned`.
6. **8 options at most.** Prefer several yes/no questions over a long choice.
7. **Short wording:** question + options within ~192 tokens (English), ~256 (multilingual).
8. **Grounded:** only keep attributes that some sample rows actually show.
9. **5–15 attributes per spec.**

Use `hint` to define edge cases ("one order id, one customer = yes"). `examples` are for labelling
and fine-tuning only; the model never sees them.

## Things to avoid

- Don't write your own loop that calls an LLM on every row: the point of Lattice is to run the
  local model at scale. Use an LLM only for framing and for the teacher sample.
- Don't edit `calibration.json` by hand, or reuse one after changing the spec (`--allow-mismatch`
  exists for emergencies; say so if you use it).
- Don't set `language: en` when the profile shows Hindi/Hinglish or other languages: use `auto`.
- Don't delete `<output>.lattice/` while a run is unfinished: it holds the checkpoint.

## Files a run produces

| File | From | What it is |
| --- | --- | --- |
| `spec.yaml`, `frame_prompt.md` | `frame` | the attribute spec; the prompt to improve it |
| `teacher_sample.csv`, `label_prompt.md` | `teacher-sample` | rows to label; the labelling prompt |
| `teacher_labels.jsonl` | you or the user | the labels |
| `calibration.json`, `disagreements.csv` | `calibrate` | per-question temperature, threshold, status; mismatches |
| `<input>_tagged.<ext>`, `<input>_tagged.run_manifest.json` | `run` | the enriched file; versions, counts, timings |
| `finetune_train.jsonl`, `finetune_eval.jsonl`, `holdout_labels.jsonl` | `finetune-export` | training and holdout rows in Laya's format; holdout labels for `calibrate` |
