"""Phase 4: fine-tune a Laya checkpoint on teacher labels, then recalibrate.

Fine-tuning is the main accuracy lever (Laya's typed-decisions checkpoint: 0.766 vs 0.362 for the
base on the same workflows). The loop:

    lattice finetune-export data.csv spec.yaml --labels teacher_labels.jsonl --holdout 0.3
    lattice finetune spec.yaml --train finetune_train.jsonl --out ./ft-checkpoint     # needs a GPU ideally
    lattice calibrate data.csv spec-ft.yaml --labels holdout_labels.jsonl             # rows never trained on

`finetune-export` writes Laya's training format (one JSON object per text:
`{"state", "questions", "expected"}`) using exactly the question wording Lattice sends at run time,
and keeps a holdout of labelled rows aside so the recalibration is honest.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from lattice.backends.laya import FALSE_KEY, TRUE_KEY, compile_spec
from lattice.calibrate import load_labels
from lattice.data import DataError, Dataset, build_state
from lattice.spec import Spec

BASE_CHECKPOINTS = {"en": "convaiinnovations/laya", "multilingual": "convaiinnovations/laya-multilingual"}


def export_finetune(spec: Spec, ds: Dataset, labels: str | Path | dict[str, dict[str, str]],
                    out_dir: str | Path, holdout: float = 0.3, seed: int = 0,
                    context_fields: list[str] | None = None) -> dict[str, Any]:
    """Write finetune_train.jsonl (Laya format) and holdout_labels.jsonl (Lattice labels format)."""
    if not 0.0 <= holdout < 1.0:
        raise ValueError("holdout must be in [0, 1)")
    if not isinstance(labels, dict):
        labels, _ = load_labels(labels, spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = {rid: i for i, rid in enumerate(ds.ids)}
    ids = sorted(rid for rid in labels if rid in pos and labels[rid])
    if not ids:
        raise DataError("no labelled ids found in the data")
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n_hold = int(round(len(ids) * holdout))
    hold, train = set(shuffled[:n_hold]), shuffled[n_hold:]
    questions = compile_spec(spec)
    fields = context_fields if context_fields is not None else (spec.context_fields or ds.context_cols)
    fields = [f for f in fields if f in ds.df.columns]
    texts, contexts = ds.texts, ds.contexts(fields)
    train_path, hold_path = out_dir / "finetune_train.jsonl", out_dir / "holdout_labels.jsonl"
    per_q: dict[str, int] = {}
    with open(train_path, "w", encoding="utf-8") as f:
        for rid in train:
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
                per_q[a.id] = per_q.get(a.id, 0) + 1
            if not expected:
                continue
            row = {"state": build_state(texts[i], contexts[i]),
                   "questions": {k: questions[k] for k in expected}, "expected": expected}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(hold_path, "w", encoding="utf-8") as f:
        for rid in sorted(hold):
            f.write(json.dumps({"id": rid, "spec": spec.spec, "labels": labels[rid]}, ensure_ascii=False) + "\n")
    return {"train": str(train_path), "holdout": str(hold_path), "train_rows": len(train),
            "holdout_rows": len(hold), "labels_per_question": per_q}


def finetune(spec: Spec, train_jsonl: str | Path, out_dir: str | Path, base: str | None = None,
             epochs: int = 4, device: str | None = "auto", **config: Any) -> dict[str, Any]:
    """Fine-tune with Laya's own recipe (laya.train.finetune) and return its summary."""
    try:
        from laya.train import TrainConfig, resolve_checkpoint_dir
        from laya.train import finetune as laya_finetune
    except ImportError as e:  # pragma: no cover
        raise ImportError('fine-tuning needs laya with torch: pip install "lattice-tags[laya]"') from e
    lang = "multilingual" if spec.language == "multilingual" else "en"
    base = base or spec.backend.checkpoint or BASE_CHECKPOINTS[lang]
    model_dir = resolve_checkpoint_dir(base)
    cfg = TrainConfig(epochs=epochs, **config)
    return laya_finetune(str(train_jsonl), model_dir, str(out_dir), config=cfg, device=device)


def spec_with_checkpoint(spec: Spec, checkpoint: str, suffix: str = "-ft") -> Spec:
    """A copy of `spec` that runs on `checkpoint` (a new spec name/hash, so it must be recalibrated)."""
    data = spec.model_dump(mode="json")
    data["backend"]["checkpoint"] = checkpoint
    if not data["spec"].endswith(suffix):
        data["spec"] = data["spec"] + suffix
    return Spec.model_validate(data)
