"""The everyday workflow on top of a project: what is done, what comes next, and the helpers the
`init`, `status`, `label`, `check`, `run`, `results` and `improve` commands share."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lattice.project import Project

COLAB_URL = ("https://colab.research.google.com/github/Siddhant-19/lattice/blob/main/"
             "notebooks/finetune_gpu.ipynb")
# Measured on a 4-core CPU with gradient checkpointing (reviews of ~55 tokens, 8 questions).
CPU_TRAIN_ITEMS_PER_S = 0.45


@dataclass
class Step:
    name: str
    state: str  # done | todo | warn | optional
    detail: str
    next_cmd: str | None = None


@dataclass
class Status:
    steps: list[Step] = field(default_factory=list)

    @property
    def next(self) -> Step | None:
        for s in self.steps:
            if s.state in ("todo", "warn") and s.next_cmd:
                return s
        return None


def count_labels(path: Path, spec) -> int:
    """Rows with at least one usable label."""
    from lattice.calibrate import load_labels

    labels, _ = load_labels(path, spec)
    return sum(1 for v in labels.values() if v)


def sample_rows(path: Path) -> int:
    import pandas as pd

    return len(pd.read_csv(path, dtype=str, keep_default_na=False)) if path.is_file() else 0


def load_calibration(path: Path):
    from lattice.calibrate import Calibration

    return Calibration.load(path) if path.is_file() else None


def status_counts(cal) -> dict[str, int]:
    counts = {"trusted": 0, "weak": 0, "failing": 0}
    for a in cal.attributes.values():
        counts[a.status] = counts.get(a.status, 0) + 1
    return counts


def counts_text(c: dict[str, int]) -> str:
    return ", ".join(f"{c.get(k, 0)} {k}" for k in ("trusted", "weak", "failing"))


def _mtime(p: Path | None) -> float:
    return p.stat().st_mtime if p is not None and p.exists() else 0.0


def project_status(proj: Project) -> Status:
    """Walk the workflow and say, per step, whether it is done and what to run next."""
    from lattice.spec import Spec

    st = Status()
    rel = proj.rel
    # 1. data
    try:
        ds = proj.dataset()
    except Exception as e:  # noqa: BLE001 - shown to the user
        st.steps.append(Step("data", "warn", f"{proj.data}: {e}", "lattice init --text-col <column>"))
        return st
    st.steps.append(Step("data", "done", f"{rel(proj.data_path)} · {len(ds):,} rows · text column "
                                         f"'{ds.text_col}'" + (f" · id '{ds.id_col}'" if ds.id_col else "")))
    # 2. questions
    if not proj.spec_path.is_file():
        st.steps.append(Step("questions", "todo", f"{proj.spec} does not exist",
                             "lattice init --template reviews|feedback|custom"))
        return st
    spec = Spec.load(proj.spec_path)
    errors = [i for i in spec.lint() if i.level == "error"]
    model = " · fine-tuned model" if spec.backend.checkpoint else ""
    if errors:
        st.steps.append(Step("questions", "warn", f"{rel(proj.spec_path)}: {len(errors)} error(s) to fix",
                             "lattice validate"))
        return st
    st.steps.append(Step("questions", "done", f"{rel(proj.spec_path)} · {len(spec.attributes)} questions{model}"))
    # 3. graded labels
    labels = proj.labels_file()
    sample = proj.sample_path()
    if labels is None:
        if sample.is_file():
            st.steps.append(Step("labels", "todo", f"label the {sample_rows(sample)} rows in "
                                 f"{rel(sample)} (or have an AI label them)", "lattice label"))
        else:
            st.steps.append(Step("labels", "todo", "pick ~120 rows to label as a test set", "lattice label"))
        return st
    n_lab = count_labels(labels, spec)
    st.steps.append(Step("labels", "done", f"{n_lab} labelled rows in {rel(labels)}"))
    # 4. check (calibration)
    cal_path = proj.calibration_path()
    cal = load_calibration(cal_path)
    if cal is None:
        st.steps.append(Step("check", "todo", "questions not measured yet", "lattice check"))
        return st
    if cal.spec_hash != spec.hash():
        st.steps.append(Step("check", "warn", "the questions changed since the last check", "lattice check"))
        return st
    if _mtime(labels) > _mtime(cal_path):
        st.steps.append(Step("check", "warn", "labels changed since the last check", "lattice check"))
        return st
    c = status_counts(cal)
    st.steps.append(Step("check", "done", counts_text(c)))
    # 5. run
    out = proj.latest_output()
    failing = c.get("failing", 0)
    if (out is None or _mtime(out) < _mtime(cal_path)) and failing:
        # `lattice run` refuses failing questions: point at the fix, not at a command that will refuse
        fix = "lattice run --force" if spec.backend.checkpoint else "lattice improve"
        st.steps.append(Step("run", "warn", f"{failing} failing question(s) block the run: rephrase them and "
                             "`lattice check` again, fine-tune with `lattice improve`, or `lattice run --force` "
                             "to run with their answers flagged for review", fix))
    elif out is None or _mtime(out) < _mtime(cal_path):
        st.steps.append(Step("run", "todo", "not run on the full file yet" if out is None else
                             "results are older than the last check", "lattice run"))
    else:
        st.steps.append(Step("run", "done", f"{rel(out)}", None))
        st.steps.append(Step("results", "done", "see the answers", "lattice results"))
    # 6. improve (optional)
    weak = c.get("weak", 0) + c.get("failing", 0)
    if weak and not spec.backend.checkpoint and st.steps[-1].next_cmd != "lattice improve":
        st.steps.append(Step("improve", "optional", f"fine-tune to lift the {weak} weak/failing question(s)",
                             "lattice improve"))
    return st


# ---------------------------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------------------------
def draw_sample(proj: Project, spec_path: Path, n: int, training: bool, seed: int = 0, tagger=None,
                pool: int = 2000) -> tuple[Path, Path, int]:
    """Write labels/<graded|training>_sample.csv and its LLM prompt. Training rows never overlap the
    graded rows (ids or texts), so the graded set stays a fair test."""
    from lattice.calibrate import label_template_rows, read_ids, teacher_sample
    from lattice.data import DataError
    from lattice.frame import label_prompt
    from lattice.spec import Spec

    ds = proj.dataset()
    spec = Spec.load(spec_path)
    exclude: set[str] = set()
    if training:
        g = proj.sample_path()
        if g.is_file():
            exclude |= set(read_ids(g))
        gl = proj.labels_jsonl_path()
        if gl.is_file():
            exclude |= set(read_ids(gl))
        if not exclude:
            raise DataError("draw and label the graded test set first (`lattice label`), so the training rows "
                            "can be kept apart from it")
    sample = teacher_sample(ds, spec, n=n, seed=seed + (1 if training else 0), tagger=tagger, pool=pool,
                            exclude_ids=exclude, distinct=bool(exclude))
    fields = [f for f in (spec.context_fields or ds.context_cols) if f in ds.df.columns]
    proj.labels_dir.mkdir(parents=True, exist_ok=True)
    sheet = label_template_rows(sample, spec, fields)
    csv_path, prompt_path = proj.sample_path(training), proj.prompt_path(training)
    sheet.to_csv(csv_path, index=False)
    rows = sheet[["id", "text", *fields]].to_dict(orient="records")
    prompt_path.write_text(label_prompt(spec, rows), encoding="utf-8")
    return csv_path, prompt_path, len(sheet)


def label_instructions(proj: Project, training: bool) -> list[str]:
    rel = proj.rel
    then = "lattice improve" if training else "lattice check"
    auto = "lattice improve --auto" if training else "lattice label --auto"
    return [
        f"Label the rows in [bold]{rel(proj.sample_path(training))}[/], one of three ways:",
        f"  1. automatically with Claude: [cyan]{auto}[/] (needs an Anthropic API key; these rows are sent "
        "to Anthropic)",
        "  2. by hand: fill each question's column with yes or no (choice and scale questions: one of the "
        "listed values; leave a cell empty if unsure), then save the CSV",
        f"  3. with an AI chatbot: give it [bold]{rel(proj.prompt_path(training))}[/] and save its reply as "
        f"[bold]{rel(proj.labels_jsonl_path(training))}[/]",
        f"then run [cyan]{then}[/]",
    ]


@dataclass
class AutoLabelResult:
    labelled: int  # rows labelled by this call
    already: int  # rows that had labels from an earlier (interrupted) call
    missing: list[str]  # rows Claude never returned
    unsure: dict[str, int]  # per question: answers of "unsure" (skipped by calibration)
    usage: Any
    model: str


def sample_label_status(proj: Project, training: bool = False) -> tuple[list[str], set[str]]:
    """(ids in the sample CSV, ids with labels in the JSONL)."""
    from lattice.calibrate import read_ids

    sample, jsonl = proj.sample_path(training), proj.labels_jsonl_path(training)
    ids = read_ids(sample) if sample.is_file() else []
    done = set(read_ids(jsonl)) if jsonl.is_file() and jsonl.stat().st_size > 0 else set()
    return ids, done


def auto_label_sample(proj: Project, spec_path: Path, training: bool = False, model: str | None = None,
                      effort: str = "medium", client=None) -> AutoLabelResult:
    """Label the sample CSV with Claude into labels/<graded|training>_labels.jsonl, appending as batches
    arrive; rows already in the JSONL are kept, so an interrupted call resumes."""
    import pandas as pd

    from lattice.autolabel import DEFAULT_MODEL, auto_label
    from lattice.spec import Spec

    model = model or DEFAULT_MODEL
    spec = Spec.load(spec_path)
    sample, jsonl = proj.sample_path(training), proj.labels_jsonl_path(training)
    df = pd.read_csv(sample, dtype=str, keep_default_na=False)
    attr_cols = {a.id for a in spec.attributes}
    ctx = [c for c in df.columns if c not in ("id", "text") and c not in attr_cols]
    _, done = sample_label_status(proj, training)
    todo = [{"id": r["id"], "text": r["text"], **{c: r[c] for c in ctx if r[c] != ""}}
            for r in df.to_dict(orient="records") if str(r["id"]) not in done]
    unsure = {a.id: 0 for a in spec.attributes}
    jsonl.parent.mkdir(parents=True, exist_ok=True)

    def save(got: dict[str, dict[str, str]]) -> None:
        with jsonl.open("a", encoding="utf-8") as f:
            for rid, labels in got.items():
                for k, v in labels.items():
                    unsure[k] += v == "unsure"
                f.write(json.dumps({"id": rid, "spec": spec.spec, "labels": labels, "labelled_by": model},
                                   ensure_ascii=False) + "\n")

    labels, usage, missing = auto_label(spec, todo, model=model, effort=effort, client=client, on_result=save)
    return AutoLabelResult(len(labels), len(done), missing, unsure, usage, model)


# ---------------------------------------------------------------------------------------------
# improve
# ---------------------------------------------------------------------------------------------
def detect_device(device: str | None) -> str:
    """'cuda', 'mps' or 'cpu' for training; an explicit device wins."""
    if device and device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def cpu_hours(items_per_epoch: int, epochs: int) -> float:
    return items_per_epoch * epochs / CPU_TRAIN_ITEMS_PER_S / 3600


def train_settings(device: str) -> dict[str, Any]:
    """Batch settings that fit: small micro-batches and gradient checkpointing off the GPU (16 GB RAM)."""
    if device == "cuda":
        return {"micro_batch": 8, "grad_accum": 2}
    return {"micro_batch": 2, "grad_accum": 8, "gradient_checkpointing": True}


def checkpoint_ref(model_dir: Path, spec_path: Path) -> str:
    rel = Path(os.path.relpath(model_dir.resolve(), spec_path.resolve().parent)).as_posix()
    return rel if rel.startswith("../") else "./" + rel


def compare(before, after) -> list[dict[str, Any]]:
    rows = []
    for k, b in before.attributes.items():
        a = after.attributes.get(k)
        rows.append({"question": k, "before": b.status, "after": a.status if a else "-",
                     "bal_before": b.metrics.get("balanced_accuracy"),
                     "bal_after": a.metrics.get("balanced_accuracy") if a else None})
    return rows


def _score(cal) -> tuple[int, int, float]:
    c = status_counts(cal)
    bals = [a.metrics.get("balanced_accuracy") for a in cal.attributes.values()]
    bals = [b for b in bals if b is not None and b == b]
    return c["trusted"], -c["failing"], (sum(bals) / len(bals) if bals else 0.0)


def is_better(before, after) -> bool:
    """More trusted questions, then fewer failing, then higher mean balanced accuracy."""
    return _score(after) > _score(before)
