"""Batch runs: chunked processing, checkpoint/resume, progress, run manifest.

Work is checkpointed into `<out>.lattice/` (one Parquet part per chunk plus `state.json`). If a run
is interrupted, rerunning the same command skips the rows already done; parts are written
atomically, so a crash never leaves a half-written chunk and no row is duplicated or lost.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from lattice import __version__
from lattice.data import Dataset
from lattice.output import default_format, write_table
from lattice.postprocess import output_columns

if TYPE_CHECKING:
    from lattice.tagger import Tagger


class RunError(RuntimeError):
    pass


@dataclass
class RunResult:
    output: Path
    manifest: Path
    rows: int
    processed: int
    resumed: int
    needs_review: int
    seconds: float
    warnings: list[str] = field(default_factory=list)


def manifest_path_for(out: Path) -> Path:
    return out.with_name(out.stem + ".run_manifest.json")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run(tagger: Tagger, ds: Dataset, out: str | Path, *, checkpoint_every: int = 500, resume: bool = True,
        force: bool = False, out_format: str | None = None, progress: bool = True,
        keep_checkpoints: bool = False, on_chunk: Any = None) -> RunResult:
    """Tag every row of `ds` and write the enriched table to `out`.

    `force` runs questions whose calibration status is `failing` (they are flagged for review on
    every row). `resume=False` discards an existing checkpoint and starts over. `on_chunk(done, total)`
    is called after each checkpoint (used by tests and custom progress displays).
    """
    out = Path(out)
    spec = tagger.spec
    cal = tagger.calibration
    warnings: list[str] = []

    # ---- trust gate --------------------------------------------------------------------------
    if cal is None:
        warnings.append("no calibration: answers use raw model probabilities and the spec's "
                        "review_threshold; run `lattice calibrate` first to measure accuracy.")
    else:
        failing = [k for k, v in cal.attributes.items() if v.status == "failing" and k in spec.attribute_ids]
        if failing and not force:
            raise RunError(f"question(s) failed calibration: {failing}. Rephrase and recalibrate, drop them, "
                           "or pass --force to run anyway (their answers will be flagged for review).")
        if failing:
            warnings.append(f"running failing question(s) with --force: {failing}")
        missing = [a for a in spec.attribute_ids if a not in cal.attributes]
        if missing:
            warnings.append(f"no calibration for {missing}: they use the default threshold.")
    missing_ctx = [f for f in spec.context_fields if f not in ds.df.columns]
    if missing_ctx:
        warnings.append(f"context field(s) {missing_ctx} not in the data; they are skipped.")

    # ---- checkpoint state ------------------------------------------------------------------
    work = out.with_name(out.name + ".lattice")
    state_file = work / "state.json"
    key = {
        "spec_hash": spec.hash(),
        "calibration_hash": cal.hash() if cal is not None else None,
        "input_hash": ds.file_hash(),
        "rows": len(ds),
        "text_col": ds.text_col,
        "id_col": ds.id_col,
        "context_fields": tagger.context_fields_for(ds),
    }
    if state_file.exists() and resume:
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        if prev.get("key") != key:
            raise RunError(f"{work} holds a checkpoint from a different spec, calibration or input. "
                           "Rerun with --restart to discard it, or choose another output path.")
    elif work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    if not state_file.exists():
        _atomic_write_text(state_file, json.dumps({"key": key, "started_at": _now()}, indent=2))

    parts = sorted(work.glob("part-*.parquet"))
    done_positions: set[int] = set()
    for p in parts:
        done_positions.update(pd.read_parquet(p, columns=["_pos"])["_pos"].tolist())
    resumed = len(done_positions)
    todo = [i for i in range(len(ds)) if i not in done_positions]

    # ---- process -------------------------------------------------------------------------------
    texts, ids = ds.texts, ds.ids
    contexts = ds.contexts(tagger.context_fields_for(ds))
    started = time.perf_counter()
    next_part = len(parts)
    progress_ctx = _progress(progress, total=len(ds), done=resumed)
    with progress_ctx as bar:
        for start in range(0, len(todo), checkpoint_every):
            chunk = todo[start:start + checkpoint_every]
            results = tagger.tag_texts([texts[i] for i in chunk], [contexts[i] for i in chunk],
                                       [ids[i] for i in chunk])
            rows = [{"_pos": i, **r.to_row()} for i, r in zip(chunk, results, strict=True)]
            part = work / f"part-{next_part:05d}.parquet"
            tmp = part.with_name(part.name + ".tmp")
            pd.DataFrame(rows).to_parquet(tmp, index=False)
            os.replace(tmp, part)
            next_part += 1
            if bar is not None:
                bar.advance(len(chunk))
            if on_chunk is not None:
                on_chunk(resumed + start + len(chunk), len(ds))
    seconds = time.perf_counter() - started

    # ---- assemble ------------------------------------------------------------------------------
    parts = sorted(work.glob("part-*.parquet"))
    tagged = (pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts
              else pd.DataFrame(columns=["_pos", *output_columns(spec)]))
    tagged = tagged.drop_duplicates("_pos", keep="last").sort_values("_pos")
    if len(tagged) != len(ds) or tagged["_pos"].tolist() != list(range(len(ds))):
        raise RunError("checkpoint is inconsistent with the input (row count mismatch); rerun with --restart")
    tagged = tagged.drop(columns="_pos").reset_index(drop=True)
    tagged = tagged[output_columns(spec)]
    clash = [c for c in tagged.columns if c in ds.df.columns]
    base = ds.df.drop(columns=clash).reset_index(drop=True)  # re-tagging an output replaces old columns
    enriched = pd.concat([base, tagged], axis=1)
    fmt = out_format or default_format(out)
    write_table(enriched, out, fmt)

    needs_review = int(enriched["needs_review"].astype(bool).sum())
    manifest = manifest_path_for(out)
    m = {
        "lattice_version": __version__,
        "created_at": _now(),
        "spec": spec.spec,
        "spec_hash": spec.hash(),
        "calibration_hash": key["calibration_hash"],
        "thresholds": {k: v[1] for k, v in tagger.post.params.items()},
        "temperatures": {k: v[0] for k, v in tagger.post.params.items()},
        "statuses": {k: v[2] for k, v in tagger.post.params.items()},
        "backend": tagger.backend.info(),
        "input": {"path": str(ds.path) if ds.path else None, "hash": key["input_hash"], "rows": len(ds),
                  "text_col": ds.text_col, "id_col": ds.id_col, "context_fields": key["context_fields"]},
        "output": {"path": str(out), "format": fmt, "rows": len(enriched)},
        "counts": {
            "processed_this_run": len(todo),
            "resumed_from_checkpoint": resumed,
            "empty_texts": int((enriched["review_reasons"].astype(str).str.contains("empty_text")).sum()),
            "truncated": int((enriched["review_reasons"].astype(str).str.contains("text_truncated")).sum()),
            "needs_review": needs_review,
        },
        "timings": {"seconds": round(seconds, 2),
                    "seconds_per_row": round(seconds / len(todo), 4) if todo else None},
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "warnings": warnings,
        "errors": [],
    }
    _atomic_write_text(manifest, json.dumps(m, indent=2, default=str))
    if not keep_checkpoints:
        shutil.rmtree(work, ignore_errors=True)
    return RunResult(output=out, manifest=manifest, rows=len(enriched), processed=len(todo), resumed=resumed,
                     needs_review=needs_review, seconds=seconds, warnings=warnings)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _NoProgress:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class _RichProgress:
    def __init__(self, total: int, done: int):
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        self.progress = Progress(TextColumn("tagging"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                                 TextColumn("ETA"), TimeRemainingColumn(), transient=False)
        self.total, self.done = total, done

    def __enter__(self):
        self.progress.__enter__()
        self.task = self.progress.add_task("tag", total=self.total, completed=self.done)
        return self

    def advance(self, n: int) -> None:
        self.progress.advance(self.task, n)

    def __exit__(self, *exc):
        return self.progress.__exit__(*exc)


def _progress(enabled: bool, total: int, done: int):
    return _RichProgress(total, done) if enabled else _NoProgress()
