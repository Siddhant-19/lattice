<h1 align="center"><img src="docs/assets/lattice-logo.png" alt="Lattice" width="480"></h1>

**Turn a pile of raw text (customer feedback, product reviews, support tickets) into a table of
structured, mostly yes/no attributes you can filter, count and pivot. Runs locally and free with
[Laya](https://huggingface.co/convaiinnovations/laya).**

```
feedback.csv  ──►  lattice  ──►  feedback_tagged.csv
"Coupon not applying for any            is_bug=yes (0.93)  affects_many=yes (0.81)
 of my customers since yesterday"       single_order=no (0.88)  needs_review=False
```

- **You bring the data and the use case.** Lattice helps you frame the right questions (templates,
  a linter for question wording, and a prompt any LLM can use to improve them).
- **Every question is measured before the full run.** Laya is fast and free but weak out of the
  box, so Lattice is built around a *calibrate-before-you-run* loop: label ~100 rows (by hand or with
  an LLM such as Claude), Lattice measures Laya per question, fits a temperature and a confidence
  threshold, and marks each question **trusted**, **weak** or **failing**. Failing questions don't
  run unless you force them.
- **Local and free.** Laya runs in your Python process. No text leaves your machine during a run;
  there is no per-row cost.
- **Batch and real time.** `lattice run` backfills thousands of rows (resumable); `Tagger.tag(text)`
  tags each new text as it arrives.

> Status: v0.1.0, an early release. The library, CLI and tests are complete. In the M0 spike
> ([docs/m0-spike.md](docs/m0-spike.md)) base Laya was **not** accurate enough zero-shot on the example
> data: only 1–3 of 8 questions per spec passed as trusted. Expect to rephrase questions and, for most
> specs, to fine-tune (see below). The calibration step tells you where you stand on your own data.
> On a CPU, budget about 1–2 s per text for 8 questions (5,000 rows ≈ 1.5–3 h); a GPU is much faster.

## Install

```bash
pip install "lattice-tags[laya] @ git+https://github.com/Siddhant-19/lattice"
```

Python 3.10+. The `[laya]` extra installs `laya==0.6.0` (with PyTorch). The first run downloads the
checkpoint from Hugging Face (about 650–810 MB) into the local cache; after that it works offline.
Pre-download it with `lattice warmup`. CPU works; a GPU is faster.

The import name is `lattice` and the command is `lattice` (the PyPI name `lattice` is taken by an
unrelated package; don't install both).

**Try it without the model.** Add `--backend fake` (or set `LATTICE_BACKEND=fake`) to any command to
use a keyword-based stand-in. The answers are not meaningful, but every step of the workflow runs.

## Quick start: five commands

Make a folder for your project, put your data file in it, and run:

```bash
lattice init reviews.csv --template reviews   # remembers the file, finds the text and id columns,
                                              # writes starter questions to spec.yaml
lattice label                                 # picks ~120 rows for you (or an AI chatbot) to label
lattice check                                 # measures each question: trusted / weak / failing
lattice run                                   # tags every row -> results/reviews_tagged.csv
lattice results                               # counts per question
lattice results --where "sizing_issue == 'yes' and rating >= 4"
```

Lost? `lattice status` shows what is done and the exact command to run next:

```
project lattice.yaml
  ✓ data       reviews.csv · 400 rows · text column 'review' · id 'review_id'
  ✓ questions  spec.yaml · 8 questions
  ✓ labels     120 labelled rows in labels/graded_labels.jsonl
  ✗ run        not run on the full file yet
  + improve    fine-tune to lift the 4 weak/failing question(s)
next: lattice run
```

- **Settings live in `lattice.yaml`**, so no command needs file names or `--text-col`. Change them with
  `lattice init --text-col body`, `lattice init -c rating` (show a column to the model) or
  `lattice init --spec other.yaml`. Commands work from any subfolder of the project.
- **Labelling** (`lattice label`): fill the yes/no columns in `labels/graded_sample.csv`, or give
  `labels/graded_label_prompt.md` to an AI chatbot such as Claude and save its reply as
  `labels/graded_labels.jsonl`. These rows are the exam the model is graded on; they are never used for
  training.
- **Questions are your call.** Templates: `reviews`, `feedback`, `custom`. `frame_prompt.md` (written
  by `init`) asks an LLM to tailor them to your data. Edit `spec.yaml`, then `lattice check` again.
- **Weak or failing questions?** `lattice improve` fine-tunes the model on more labelled rows,
  measures it again on the same exam, and switches the project to it only if it is better.

Project folder layout:

```
lattice.yaml                  settings
spec.yaml                     your questions          spec.calibration.json   what `check` measured
labels/graded_sample.csv      rows to label           labels/graded_labels.jsonl  labels from an LLM
results/reviews_tagged.csv    the output of `run`
improve/                      training data and the fine-tuned model (`lattice improve`)
spec-ft.yaml                  the questions on the fine-tuned model
```

## Step by step (power users)

Every stage is also its own command with explicit files and flags, for scripts and pipelines. In a
project they fill in what you leave out; outside one, pass everything. The repo ships two examples
with known labels: `examples/reviews` and `examples/feedback`.

```bash
cd examples/reviews

# 1. Profile: rows, lengths, languages, duplicates, a sample
lattice profile reviews.csv --text-col review --id-col review_id

# 2. Frame: a starter spec from a template + frame_prompt.md for an LLM to improve it
lattice frame --use-case reviews --data reviews.csv --text-col review \
  --describe "Find reviews that complain about sizing, delivery or quality" --out my-spec.yaml

# 3. Validate: lint the wording, estimate runtime
lattice validate my-spec.yaml --data reviews.csv --text-col review

# 4. Preview: answers on 20 rows
lattice preview reviews.csv my-spec.yaml --text-col review --id-col review_id -n 20

# 5. Teacher sample: 100 rows to label (CSV for people, label_prompt.md for an LLM)
lattice teacher-sample reviews.csv my-spec.yaml --text-col review --id-col review_id -n 100 --pre-tag

# 6. Calibrate: per-question accuracy, coverage and status -> calibration.json
lattice calibrate reviews.csv my-spec.yaml --labels teacher_labels.jsonl \
  --text-col review --id-col review_id

# 7. Run: the full file, with a progress bar and ETA; rerun the same command to resume.
#    It refuses questions that calibrate marked "failing": rephrase or drop them and
#    recalibrate, or add --force to run them anyway (their answers are flagged for review).
lattice run reviews.csv my-spec.yaml --calibration calibration.json --text-col review --id-col review_id

# 8. Use it
lattice summary reviews_tagged.csv
lattice filter reviews_tagged.csv "sizing_issue == 'yes' and rating >= 4"
```

The example folders already contain `teacher_labels.jsonl` for 120 rows, so you can run steps
6–8 straight away with the shipped `reviews-v1.yaml`.

## The attribute spec

A versioned YAML file, the single source of truth for a run:

```yaml
spec: feedback-v1              # name + version: bump it when you change questions
language: auto                 # auto | en | multilingual (Hindi/Hinglish and 100+ languages)
review_threshold: 0.70         # default confidence bar; calibrate sets one per question
context_fields: [merchant_tier, channel]   # extra columns shown to the model with the text
long_text: truncate            # truncate | long_context (up to 8,192 tokens) | chunk
attributes:
  - id: mentions_multiple_customers
    type: yes_no
    question: "The feedback says that many customers or users are affected."
    hint: "'all my customers', 'many users', 'everyone' = yes."
  - id: single_order_incident
    type: yes_no
    question: "The feedback is about one specific order, payment, booking or customer."
  - id: request_type
    type: choice
    question: "What is the feedback mainly asking for?"
    options:
      bug_fix: "Fix something broken"
      new_feature: "Add something that does not exist"
      other: "None of the above"
  - id: urgency
    type: scale
    question: "How urgent is this for the business?"
    levels: [low, medium, high, critical]
derived:                       # rules over other attributes, computed after the model
  - id: likely_systemic
    rule: "mentions_multiple_customers == 'yes' and single_order_incident == 'no'"
```

- `yes_no` (the main type), `choice` (one of N), `scale` (ordered levels).
- `yes_no` is sent to Laya as a two-option `choice` (`true` = your statement, `false` = "The text
  does not say this."), never as Laya's `noul` type, which can answer a confident "no" on clearly
  positive text (Laya issue #156). This encoding was picked in the M0 spike; answers come back as `yes`/`no`.
- `hint` is shown to the model; `examples` (`[{text, answer}]`) are only used for labelling and
  fine-tuning.
- `derived` rules use a small, safe expression language: `==`, `!=`, `<`, `>=`, `in`, `and`, `or`,
  `not`, parentheses. If any input is `unsure`, the derived value is `unsure`.
- Optional `backend:` section: `checkpoint` (a Hub id, or a local fine-tuned dir; a path starting
  with `./` or `../` is relative to the spec file), `revision`,
  `device`, `batch_size`.

### Writing questions that a small model can answer

Laya is a ~400M-parameter encoder that reads the text once. It is good at "is this observable in
the text?" and bad at inference. `lattice validate` checks these rules:

1. **One fact per question.** Split "is this a bug or a missing feature" into two questions.
2. **Observable, not inferential.** "Does this apply to a wider set of customers?" is an inference.
   Ask for the signals instead (`mentions_multiple_customers`, `describes_product_wide_behaviour`,
   `single_order_incident`) and combine them with a `derived` rule.
3. **Write it as a statement to verify:** "The review complains about the size or fit of the product."
4. **Self-explanatory option keys** (`sizing_issue`, not `q4`): the model reads keys more than descriptions.
5. **Always include an escape option** (`other`, `not_mentioned`) in choice questions.
6. **Keep options few** (8 or fewer).
7. **Keep wording short:** question + options must fit ~192 tokens (English) / ~256 (multilingual).
8. **Ground it in the data:** drop attributes that almost no sample rows support.
9. **Use 5–15 attributes per spec.**

## Calibration: how trust is measured

`lattice teacher-sample` picks a stratified sample (by text length; with `--pre-tag` it also
oversamples rows the model thinks are "yes", so rare attributes get enough positives). Label it:

- **by hand:** fill one column per attribute in `teacher_sample.csv` and pass the CSV as `--labels`;
- **with an LLM:** give it `label_prompt.md` and save the answer as `teacher_labels.jsonl`
  (one line per text: `{"id": "...", "labels": {"is_bug": "yes", ...}}`). Only these ~100 rows are
  shown to the LLM. Lattice itself never calls an LLM.

`lattice calibrate` then reports for each question: raw accuracy, macro-F1, expected calibration
error before and after a temperature fit, the chosen confidence threshold τ, **coverage** (share of
rows auto-accepted), **accepted accuracy** (accuracy on those rows) and **balanced accuracy** (the
average, over answers, of how often rows with that true answer are answered correctly). Balanced
accuracy matters when "yes" is rare: a question that always says "no" can be 90% accurate but
scores 0.5. The status:

| Status | Rule (defaults; change with `--target-accuracy`, `--target-coverage`, `--weak-accuracy`, `--target-balanced`) |
| --- | --- |
| trusted | accepted accuracy ≥ 90% while auto-accepting ≥ 60% of rows, and balanced accuracy ≥ 0.75 |
| weak | accepted accuracy ≥ 80% at some useful coverage (≥ 20%), and balanced accuracy ≥ 0.60 |
| failing | neither: `lattice run` refuses it unless `--force` |

Rows where the teacher and the model disagree go to `disagreements.csv`; read them to spot vague
questions or wrong labels. Fix weak or failing questions by rephrasing (then recalibrate), dropping
them, or fine-tuning. Calibration is tied to the spec hash: edit the spec and you must recalibrate.

## Output

Same format as the input (or `--format parquet|csv|xlsx|jsonl|tsv`), with every original column
kept and added:

| Column | Meaning |
| --- | --- |
| `attr_<id>` | `yes` / `no` / `unsure` for yes_no; the option or level for choice and scale; derived values |
| `attr_<id>_p` | calibrated probability of the chosen value |
| `needs_review` | `True` if any answer is below its threshold, a forced failing question ran, the text was truncated, or it was empty |
| `review_reasons` | e.g. `sizing_issue:low_confidence;text_truncated` |

Next to it, `<output>.run_manifest.json` records the spec version and hash, the Laya version and
checkpoint revisions, calibration hash, thresholds, row counts, timings and warnings.

`lattice summary` gives per-attribute counts, unsure rate, review share and the top co-occurring
pairs; `lattice filter "<expression>"` gives a count and the matching rows (`--out` to save them).
Every command that prints results also takes `--json`.

## Python API

```python
from lattice import Spec, Dataset, Tagger, calibrate

spec = Spec.load("feedback-v1.yaml")
spec.validate()                                   # raises on errors, returns warnings
ds = Dataset.load("feedback.csv", text_col="feedback", id_col="ticket_id",
                  context_cols=["merchant_tier"])

tagger = Tagger(spec)                             # loads Laya once
tagger.preview(ds, n=20)                          # a DataFrame
calibrate(tagger, ds, labels="teacher_labels.jsonl", out="calibration.json")

tagger = Tagger(spec, calibration="calibration.json")
tagger.tag_file(ds, out="feedback_tagged.csv")    # batch, resumable
tagger.tag("Checkout keeps failing on UPI for everyone")   # real time
```

The CLI is a thin wrapper over this API.

## Real time

Create one `Tagger` per process at start-up and reuse it: loading takes seconds, a call takes
about 1 s per text for an 8-question spec on a 4-core CPU (measured in the M0 spike; Laya reports
about 160 ms on a T4 GPU).

```python
tagger = Tagger.from_spec("feedback-v1.yaml", calibration="calibration.json")  # loads now
result = tagger.tag("Coupon not applying for any of my customers since yesterday",
                    context={"merchant_tier": "mid"})
# {"is_bug": {"value": "yes", "p": 0.93}, ..., "needs_review": False, "review_reasons": []}
```

One process holds one copy of the model (about 1–2 GB RAM); for more throughput, run several worker
processes or use `tag_many()` on small batches. The library has no HTTP server;
[`examples/realtime_fastapi.py`](examples/realtime_fastapi.py) shows how to wrap it in one.

## Long texts and languages

`lattice profile` reports how many rows are over the model's window and which languages it sees,
and recommends settings:

- `language: auto` lets Laya route each text to its English or multilingual checkpoint;
  `en` / `multilingual` pins one. Hindi and Hinglish need `multilingual` (or `auto`).
- `long_text: truncate` (default; truncated rows are flagged), `long_context` (the multilingual
  checkpoint with an 8,192-token window), or `chunk` (split into sentences; yes if any chunk says yes).

## Fine-tuning (when calibration isn't enough)

Fine-tuning is the main way to improve accuracy: Laya's own fine-tuned checkpoint scores 0.766 vs
0.362 for the base model on the same workflows. In the M0 spike most questions failed zero-shot, so
plan on it.

**In a project, `lattice improve` does it all.** The first time, it picks about 300 training rows (never
the rows you graded) for you to label, the same way as `lattice label`. Run it again once they are
labelled: it trains, measures the new model on your graded rows, prints a before/after table per
question, and switches the project to the new model only if it is better. Without a GPU it stops
first, tells you how long training would take here, and points to the Colab notebook below
(`lattice improve --cpu` trains here anyway).

**It needs a GPU.** On a 4-core CPU, training runs at one item every 1–2 seconds, and each labelled row
gives one item per question, so a few hundred rows take hours (400 real reviews: 3 hours). A free Colab or Kaggle T4 is enough:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Siddhant-19/lattice/blob/claude/lattice-v0.1/notebooks/finetune_gpu.ipynb)

[`notebooks/finetune_gpu.ipynb`](notebooks/finetune_gpu.ipynb) runs the whole loop: baseline
calibration, export, fine-tune, recalibration on the same holdout, a before/after table per question,
and a downloadable folder (or a private Hugging Face Hub upload). A run on the shipped example only checks the
pipeline: its texts reuse training sentences, so scores there are near 100%
([docs/finetune-example-run.md](docs/finetune-example-run.md)). On 550 real Amazon reviews, fine-tuning
took 6 of 8 questions from weak or failing to trusted, and broke two with lopsided training labels
([docs/amazon-fashion-run.md](docs/amazon-fashion-run.md)). On Kaggle, use *File → Import
notebook* with the GitHub URL, and turn on a GPU and Internet.

**Labels.** Step by step in [docs/preparing-your-data.md](docs/preparing-your-data.md). Keep two sets:
- a **holdout**: the teacher sample you calibrated on (about 100–150 rows); it is never trained on.
- **training rows**: other labelled rows, a few hundred, with at least 20–30 "yes" rows for each
  yes/no question. Draw them with `lattice teacher-sample --exclude <graded sample> --pre-tag`, which
  leaves out the graded rows and their texts, and oversamples likely "yes" rows.

The same steps by hand:

```bash
# Rows in teacher_labels.jsonl become the holdout. Training rows whose text duplicates a holdout text
# are dropped too.
lattice finetune-export data.csv spec.yaml --labels train_labels.jsonl --holdout-from teacher_labels.jsonl -o ft-data
lattice finetune spec.yaml --train ft-data/finetune_train.jsonl --eval ft-data/finetune_eval.jsonl \
  --out ./ft-checkpoint --device cuda
lattice calibrate data.csv spec-ft.yaml --labels ft-data/holdout_labels.jsonl -o calibration-ft.json
```

(With a single labels file, use `--holdout 0.3` instead of `--holdout-from` to hold out a random 30%.)

`finetune` uses Laya's own training recipe and writes `spec-ft.yaml`. That spec's
`backend.checkpoint` is a path relative to the spec file (`./ft-checkpoint`), so the spec, its
calibration and the checkpoint stay valid when you move the folder, for example from Colab to your
laptop. Use `--checkpoint-ref owner/name` instead when you upload the checkpoint to the Hub. A
checkpoint is about 800 MB. Out of memory on the GPU: `--micro-batch 4`.

## Reproducibility and privacy

- Same spec, same data, same Laya version and checkpoint revision give the same output. Lattice pins
  `laya==0.6.0` and loads Laya's reviewed checkpoint revisions by default; the manifest records both.
  Laya's newer "vega" engine is switched off for this reason.
- The only network call is the one-time checkpoint download. If you use an LLM to label, only the
  teacher sample is shared with it.

## Using Lattice from Claude Code or another coding agent

[AGENTS.md](AGENTS.md) describes the workflow, the question rules and the decision points for a
coding agent. Point your agent at it.

## Development

```bash
git clone https://github.com/Siddhant-19/lattice && cd lattice
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && pytest                         # unit tests use the fake backend: no download
pip install -e ".[laya]" && pytest -m laya tests/smoke -s   # real model smoke test
python scripts/make_example_data.py           # regenerate the example datasets
```

The backend interface (`lattice.backends.base.Backend`: `load()`, `predict(states, spec)`, `info()`)
lets other decision models plug in without touching the rest.

## License

Apache-2.0, the same as Laya.
