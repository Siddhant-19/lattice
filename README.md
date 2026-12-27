<h1 align="center"><img src="docs/assets/lattice-logo.png" alt="Lattice" width="480"></h1>

<p align="center"><b>Turn piles of customer text into a table you can count, filter and chart.</b><br>
Free, private and running on your own computer.</p>

---

## What it does

You have thousands of reviews, support tickets or feedback messages. You want answers like *"how
many people complain about sizing?"* or *"which bugs affect many customers?"*. Reading them all takes
days.

Lattice reads every row for you and answers the same short questions about each one. For example:

| review | sizing issue | delivery | quality complaint | would recommend |
| --- | --- | --- | --- | --- |
| "Runs two sizes small, had to send it back." | **yes** | no | no | no |
| "Arrived a day early, fits perfectly. Buying another!" | no | **yes** | no | **yes** |
| "Fabric feels cheap and started pilling after one wash." | no | no | **yes** | no |

The result is your original file with a new column for each question. Open it in Excel, Google
Sheets or any BI tool and count, filter or chart as usual.

## Why Lattice

- **🔒 Private.** The model runs on your own machine. Your data is never sent anywhere while
  Lattice tags it.
- **💸 Free at any scale.** Tagging has no cost per row: 100 rows or 100,000. Only the one-off
  labelling of a few hundred rows uses a paid API.
- **✅ Checks its own work.** Before the full run, Lattice grades each question against a small
  set of rows you have labelled. It runs only the questions it answers well, so you know which
  numbers you can trust.
- **📈 Gets better with your data.** If a question isn't good enough yet, Lattice can train the
  model on your own examples.
- **⚡ Batch or live.** Tag a whole file once, or tag each new message as it arrives in your app.

It is built on [Laya](https://huggingface.co/convaiinnovations/laya), a small, open decision model.

## How it works

1. **Ask.** Pick your questions, e.g. *"The review complains about the size or fit."* Ready-made
   sets exist for reviews and for product feedback.
2. **Label a few, automatically.** `lattice label --auto` has Claude answer the questions for about
   120 rows. These rows are the exam. You can also label them by hand.
3. **Check.** Lattice sits the exam and rates every question **trusted**, **weak** or **failing**.
4. **Run.** It tags every row and flags the answers it is unsure about for a human to look at.
5. **Improve.** `lattice improve --auto` has Claude label a few hundred more rows, then fine-tunes
   the model on them to raise its grades. For most question sets this is the step that makes the
   answers trustworthy (see [What to expect](#what-to-expect)).

## Get started

You need Python 3.10 or newer.

```bash
pip install "lattice-tags[laya,auto] @ git+https://github.com/Siddhant-19/lattice"
```

Automatic labelling uses Claude, so sign in to Anthropic once:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Put your file in a folder, open a terminal there, and run:

```bash
lattice init reviews.csv --template reviews   # set up: finds your text column, writes starter questions
lattice label --auto                          # Claude labels ~120 rows as the exam
lattice check                                 # grades each question
lattice improve --auto                        # Claude labels ~300 more rows, then the model trains on them
lattice run                                   # tags every row
lattice results                               # shows the counts
```

`lattice improve` needs a GPU to finish in minutes; without one it tells you how long training would
take and links a free Colab notebook. Skip it if `check` already rates your questions trusted.

Then ask questions of the results:

```bash
lattice results --where "sizing_issue == 'yes' and rating >= 4"
```

Not sure what to do next? `lattice status` shows each step's progress and the next command to run.

The first run downloads the model once (about 800 MB). After that, Lattice works offline.

## What to expect

Lattice is an early release (v0.1). Out of the box, the model is a rough first pass: on real
reviews, none of eight starter questions was accurate enough to trust. Lattice tells you this
before you rely on the numbers.

Training on your own labelled rows is what makes it good. On 550 real Amazon fashion reviews,
fine-tuning lifted **6 of 8 questions to trusted**.
[See the full results](docs/amazon-fashion-run.md).

**Speed:** about 1–2 seconds per text on a 4-core CPU, so 5,000 rows take a few hours. A GPU
is much faster. Fine-tuning needs a GPU; a free one on
[Google Colab](https://colab.research.google.com/github/Siddhant-19/lattice/blob/main/notebooks/finetune_gpu.ipynb)
is enough.

## Questions

**Do I have to label anything by hand?**
No. `--auto` has Claude do the labelling. It costs a little (tokens for a few hundred short texts), and
the labels come from Claude, not a person, so it's worth spot-checking a few.

**Do I have to train the model myself?**
Today, usually yes: the model needs training on your questions before most of them are trustworthy.
`lattice improve --auto` does it for you without any manual work, but it needs a GPU (or a few hours
on a CPU). Pre-trained models for the built-in question sets, which would skip this step, are planned.

**Does my data leave my computer?**
Tagging runs entirely on your machine. Only the rows being labelled (about 120, plus about 300 if you
run `improve --auto`) are sent to Anthropic's API. Label by hand if they must not leave.

**Do I need a GPU?**
No, a normal CPU works for tagging. A GPU makes it faster, and fine-tuning really needs one.

**Which languages does it handle?**
English, plus Hindi, Hinglish and 100+ other languages through Laya's multilingual model.

**Can I write my own questions?**
Yes. Questions live in a simple `spec.yaml` file. Short, factual yes/no questions work best: *"the
review mentions delivery"* rather than *"is the customer likely to churn?"*.

**Can I use it from my own code or app?**
Yes. There is a Python API, and it can tag a single message in real time. See the
[guide](docs/guide.md#python-api).

**Can an AI coding agent drive it?**
Yes. Point Claude Code or another agent at [AGENTS.md](AGENTS.md).

## Learn more

- **[Guide](docs/guide.md):** every command, the question format, how grading works, the output
  columns, the Python API and fine-tuning.
- **[Preparing your data](docs/preparing-your-data.md):** labelling the exam and the training rows.
- **[Results on real reviews](docs/amazon-fashion-run.md):** what fine-tuning did on 550 Amazon
  reviews.
- **Examples:** [`examples/reviews`](examples/reviews) and [`examples/feedback`](examples/feedback),
  with labels included so you can try every step.

## License

Apache-2.0, the same as Laya.
