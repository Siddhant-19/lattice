# Preparing your own data for fine-tuning

The goal is two sets of labelled rows from your own feedback that never overlap:

| set | rows | used for | file |
| --- | --- | --- | --- |
| **graded** (teacher sample) | 100–150 | calibration, before and after fine-tuning; never trained on | `teacher_labels.jsonl` |
| **training** | 300–500 | fine-tuning | `train_labels.jsonl` |

Then `notebooks/finetune_gpu.ipynb` (with `EXAMPLE = None`) tells you, question by question, whether
fine-tuning helped.

> **Shortcut: no labelling by hand.** In a project, `lattice label --auto` and
> `lattice improve --auto` draw both sets and have Claude label them through Anthropic's API (see
> [Automatic labelling](guide.md#automatic-labelling)). This page is the manual route, for when the
> rows must not leave your machine or you want to control each file.

> **Keep real data out of the Lattice repository.** It is public. Work in a separate folder, and
> upload files to Colab or Kaggle only if your data policy allows it.

## 1. Export your feedback

One file (CSV, XLSX, JSONL or Parquet), one row per piece of feedback:

- an **id** column: unique and stable (ticket id, review id);
- a **text** column: the feedback itself;
- optional **context** columns the questions may need (merchant tier, channel, rating, product).

Thousands of rows is fine; you will label only a few hundred. Check it:

```bash
lattice profile feedback.csv --text-col text --id-col id
```

Look at duplicates and languages. The English model reads the first 512 tokens of each text;
`profile` reports how many texts run past that.

## 2. Write or adapt the spec

Start from the template and edit the questions to match what you need to know:

```bash
lattice frame --use-case feedback --data feedback.csv --text-col text --id-col id --out my-spec-v1.yaml
lattice validate my-spec-v1.yaml --data feedback.csv --text-col text
```

Fix every lint error; read the warnings. Question wording matters more than anything else here
([guide](guide.md#writing-questions-that-a-small-model-can-answer)). Fine-tuning learns the questions you
give it, so freeze the wording before you label: changing a question later means relabelling.

## 3. Label the graded set

```bash
lattice teacher-sample feedback.csv my-spec-v1.yaml -n 150 --pre-tag --pool 500 \
  --text-col text --id-col id -o graded
```

`--pre-tag` runs the base model on 500 rows (about 1 s per row on a CPU) so that rare "yes" answers
get into the sample. This writes `graded/teacher_sample.csv` and `graded/label_prompt.md`. Label them
either way:

- **by hand:** fill one column per question in the CSV;
- **with an LLM:** give it `label_prompt.md` and save its answer as `graded/teacher_labels.jsonl`.
  Check 20–30 of its labels by hand before trusting the rest.

Then measure the base model:

```bash
lattice calibrate feedback.csv my-spec-v1.yaml --labels graded/teacher_labels.jsonl \
  --text-col text --id-col id -o calibration-base.json
```

If enough questions are already trusted, you may not need to fine-tune at all.

## 4. Label the training set

Draw a second sample that leaves out every graded row and every row with the same text:

```bash
lattice teacher-sample feedback.csv my-spec-v1.yaml -n 400 --exclude graded/teacher_sample.csv \
  --pre-tag --pool 1500 --rare-share 0.15 --text-col text --id-col id -o train
```

`--rare-share 0.15` fills up to 15% of the sample per yes/no question with rows the base model thinks
are "yes". Then label `train/teacher_sample.csv` the same way, saving `train/train_labels.jsonl`.

## 5. Check before you spend GPU time

```bash
lattice finetune-export feedback.csv my-spec-v1.yaml --labels train/train_labels.jsonl \
  --holdout-from graded/teacher_labels.jsonl --text-col text --id-col id -o ft-data
```

It warns about any yes/no question with fewer than 20 "yes" training rows. For those questions:

- label more: draw another sample with `--exclude` given both earlier sample files, and a new
  `--seed`; or
- accept that the question stays weak, or drop it.

## 6. Fine-tune

Open the notebook in Colab or Kaggle, upload four files (data, spec, `train_labels.jsonl`,
`teacher_labels.jsonl`), set `EXAMPLE = None` and the paths and column names in the first cell, and
run all cells. On a T4 GPU it should take well under an hour for a few hundred rows (on a 4-core
CPU, about 1 training item per second: one item per question per row).

Come back with `comparison.csv`. It shows, per question, the status, accuracy and balanced accuracy
before and after fine-tuning, on rows the model never saw.
