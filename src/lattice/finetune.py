"""Phase 4: fine-tune a Laya checkpoint on teacher labels, then recalibrate.

Fine-tuning is the main accuracy lever (Laya's typed-decisions checkpoint: 0.766 vs 0.362 for the
base on the same workflows). The loop:

    lattice finetune-export data.csv spec.yaml --labels teacher_labels.jsonl --holdout 0.3
    lattice finetune spec.yaml --train finetune_train.jsonl --eval finetune_eval.jsonl --out ./ft-checkpoint
    lattice calibrate data.csv spec-ft.yaml --labels holdout_labels.jsonl             # rows never trained on

`finetune-export` writes Laya's training format (one JSON object per text:
`{"state", "questions", "expected"}`) using exactly the question wording Lattice sends at run time,
and keeps a holdout of labelled rows aside so the recalibration is honest. The holdout is either a
random share of the labels or, with `holdout_from`, the ids in another labels file (for example the
teacher sample you calibrated the base model on, so base and fine-tuned scores compare directly).

Fine-tuning needs a GPU in practice (about 1 training item per second on a 4-core CPU; each labelled
row gives one item per question). notebooks/finetune_gpu.ipynb runs the loop on Colab or Kaggle.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from lattice.backends.laya import FALSE_KEY, TRUE_KEY, compile_spec
from lattice.calibrate import load_labels
from lattice.data import DataError, Dataset, build_state
from lattice.spec import Spec

BASE_CHECKPOINTS = {"en": "convaiinnovations/laya", "multilingual": "convaiinnovations/laya-multilingual"}


def export_finetune(spec: Spec, ds: Dataset, labels: str | Path | dict[str, dict[str, str]],
                    out_dir: str | Path, holdout: float = 0.3, seed: int = 0,
                    context_fields: list[str] | None = None,
                    holdout_from: str | Path | dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    """Write the fine-tuning files.

    - finetune_train.jsonl: training rows in Laya's format.
    - finetune_eval.jsonl: the holdout rows in Laya's format (for `laya.train`'s before/after report).
    - holdout_labels.jsonl: the holdout rows in Lattice's labels format (for `lattice calibrate`).

    With `holdout_from`, the holdout is exactly the labelled ids in that labels file (merged with
    `labels`) and `holdout` is ignored; no row from it is trained on.
    """
    if not 0.0 <= holdout < 1.0:
        raise ValueError("holdout must be in [0, 1)")
    if not isinstance(labels, dict):
        labels, _ = load_labels(labels, spec)
    labels = {k: dict(v) for k, v in labels.items()}
    fixed_hold: set[str] | None = None
    if holdout_from is not None:
        if not isinstance(holdout_from, dict):
            holdout_from, _ = load_labels(holdout_from, spec)
        fixed_hold = {k for k, v in holdout_from.items() if v}
        for k, v in holdout_from.items():
            labels.setdefault(k, {}).update(v)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = {rid: i for i, rid in enumerate(ds.ids)}
    ids = sorted(rid for rid in labels if rid in pos and labels[rid])
    if not ids:
        raise DataError("no labelled ids found in the data")
    if fixed_hold is not None:
        hold = fixed_hold & set(ids)
        train = [rid for rid in ids if rid not in hold]
        if not train:
            raise DataError("every labelled row is in the holdout; nothing left to train on")
    else:
        rng = random.Random(seed)
        shuffled = ids[:]
        rng.shuffle(shuffled)
        n_hold = int(round(len(ids) * holdout))
        hold, train = set(shuffled[:n_hold]), shuffled[n_hold:]
    questions = compile_spec(spec)
    fields = context_fields if context_fields is not None else (spec.context_fields or ds.context_cols)
    fields = [f for f in fields if f in ds.df.columns]
    texts, contexts = ds.texts, ds.contexts(fields)
    train_path, eval_path = out_dir / "finetune_train.jsonl", out_dir / "finetune_eval.jsonl"
    hold_path = out_dir / "holdout_labels.jsonl"

    def laya_row(rid: str) -> dict[str, Any] | None:
        i = pos[rid]
        expected: dict[str, Any] = {}
        for a in spec.attributes:
            v = labels[rid].get(a.id)
            if v is None:
                continue
            # yes_no is a 2-option choice keyed true/false; scale is a score keyed by level index.
            if a.type == "scale":
                expected[a.id] = a.values.index(v)
            elif a.type == "yes_no":
                expected[a.id] = TRUE_KEY if v == "yes" else FALSE_KEY
            else:
                expected[a.id] = v
        if not expected:
            return None
        return {"state": build_state(texts[i], contexts[i]),
                "questions": {k: questions[k] for k in expected}, "expected": expected}

    # A training row with the same text as a holdout row (whatever its context fields) would leak the
    # answer into the recalibration, so it is dropped (and counted).
    hold_texts = {texts[pos[r]].strip().casefold() for r in hold}
    per_q: dict[str, int] = {}
    yes_per_q: dict[str, int] = {}
    n_train = n_overlap = 0
    with open(train_path, "w", encoding="utf-8") as f:
        for rid in train:
            row = laya_row(rid)
            if row is None:
                continue
            if texts[pos[rid]].strip().casefold() in hold_texts:
                n_overlap += 1
                continue
            n_train += 1
            for k in row["expected"]:
                per_q[k] = per_q.get(k, 0) + 1
                if labels[rid][k] == "yes":
                    yes_per_q[k] = yes_per_q.get(k, 0) + 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(eval_path, "w", encoding="utf-8") as fe, open(hold_path, "w", encoding="utf-8") as fh:
        for rid in sorted(hold):
            row = laya_row(rid)
            if row is not None:
                fe.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"id": rid, "spec": spec.spec, "labels": labels[rid]}, ensure_ascii=False) + "\n")
    if n_train == 0:
        raise DataError("no training rows left: every labelled row is held out or duplicates a holdout text")
    warnings = [f"{a.id}: only {yes_per_q.get(a.id, 0)} 'yes' rows to train on; aim for 20+"
                for a in spec.attributes if a.type == "yes_no" and a.id in per_q and yes_per_q.get(a.id, 0) < 20]
    if n_overlap:
        warnings.insert(0, f"dropped {n_overlap} training row(s) whose text duplicates a holdout row")
    return {"train": str(train_path), "eval": str(eval_path), "holdout": str(hold_path),
            "train_rows": n_train, "holdout_rows": len(hold), "dropped_duplicates_of_holdout": n_overlap,
            "labels_per_question": per_q,
            "yes_per_question": yes_per_q, "warnings": warnings}


def finetune(spec: Spec, train_jsonl: str | Path, out_dir: str | Path, base: str | None = None,
             epochs: int = 4, device: str | None = "auto", eval_jsonl: str | Path | None = None,
             keep_latest: bool = False, **config: Any) -> dict[str, Any]:
    """Fine-tune with Laya's own recipe (laya.train.finetune) and return its summary.

    `eval_jsonl` (finetune_eval.jsonl from export_finetune) gives Laya's before/after report on rows
    never trained on. `config` goes to laya.train.TrainConfig (micro_batch, grad_accum, encoder_lr, ...).
    Laya also saves a `checkpoint_latest/` copy after each epoch (as big as the model); it is removed
    after a successful run unless `keep_latest`.
    """
    try:
        from laya.train import TrainConfig, resolve_checkpoint_dir
        from laya.train import finetune as laya_finetune
    except ImportError as e:  # pragma: no cover
        raise ImportError('fine-tuning needs laya with torch: pip install "lattice-tags[laya]"') from e
    lang = "multilingual" if spec.language == "multilingual" else "en"
    base = base or spec.resolved_checkpoint() or BASE_CHECKPOINTS[lang]
    model_dir = base if Path(base).is_dir() else resolve_checkpoint_dir(base)
    if eval_jsonl is not None and Path(eval_jsonl).stat().st_size > 0:
        config.setdefault("eval_data", str(eval_jsonl))
    cfg = TrainConfig(epochs=epochs, **config)
    summary = laya_finetune(str(train_jsonl), model_dir, str(out_dir), config=cfg, device=device)
    latest = Path(out_dir) / "checkpoint_latest"
    if not keep_latest and latest.is_dir():
        shutil.rmtree(latest)
    return summary


def eval_table(summary: dict[str, Any]) -> list[tuple[str, float | None, float | None]]:
    """(metric, before, after) rows from laya.train's report, for printing."""
    rep = summary.get("train_report") or {}
    before, after = rep.get("before") or {}, rep.get("after") or {}
    return [(m, before.get(m), after.get(m)) for m in ("accuracy", "loss", "ece", "brier_top1", "mean_confidence")
            if m in before or m in after]


def spec_with_checkpoint(spec: Spec, checkpoint: str, suffix: str = "-ft") -> Spec:
    """A copy of `spec` that runs on `checkpoint` (a new spec name/hash, so it must be recalibrated)."""
    data = spec.model_dump(mode="json")
    data["backend"]["checkpoint"] = checkpoint
    if not data["spec"].endswith(suffix):
        data["spec"] = data["spec"] + suffix
    return Spec.model_validate(data)
