"""Calibrate-before-you-run: measure the model against teacher labels, per question.

1. `teacher_sample` picks a stratified sample to label (by a person or an LLM).
2. `calibrate` compares the model with those labels for every question, fits one temperature per
   question, picks a confidence threshold, and gives each question a status:
     trusted  accepted-accuracy >= 90% while auto-accepting >= 60% of rows
     weak     accepted-accuracy >= 80% at some useful coverage
     failing  otherwise (`lattice run` refuses it unless --force)
3. The result is saved to calibration.json, tied to the spec hash and the backend/checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.optimize import minimize_scalar

from lattice import __version__
from lattice.data import FORMATS, DataError, Dataset, estimate_tokens, read_table
from lattice.spec import UNSURE, YES, Attribute, Spec

if TYPE_CHECKING:
    from lattice.tagger import Tagger

Status = Literal["trusted", "weak", "failing", "uncalibrated"]


# ---------------------------------------------------------------------------------------------
# Calibration file
# ---------------------------------------------------------------------------------------------
class Targets(BaseModel):
    trusted_accuracy: float = 0.90
    trusted_coverage: float = 0.60
    weak_accuracy: float = 0.80
    weak_coverage: float = 0.20
    # Balanced accuracy = mean over answers of the share of accepted rows with that true answer that the
    # model gets right. A question that always says "no" scores 0.5 however high its accuracy,
    # so these bars stop rare-"yes" questions from passing by never finding anything (seen in M0).
    trusted_balanced: float = 0.75
    weak_balanced: float = 0.60
    min_accepted: int = 5


class AttrCalibration(BaseModel):
    temperature: float = 1.0
    threshold: float
    status: Status
    metrics: dict[str, Any] = Field(default_factory=dict)


class Calibration(BaseModel):
    lattice_version: str = __version__
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    spec: str
    spec_hash: str
    backend: dict[str, Any] = Field(default_factory=dict)
    n_labels: int = 0
    targets: Targets = Field(default_factory=Targets)
    attributes: dict[str, AttrCalibration] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"calibration file not found: {p}")
        return cls.model_validate_json(p.read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    def hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"created_at"})
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# Teacher sample
# ---------------------------------------------------------------------------------------------
def teacher_sample(ds: Dataset, spec: Spec, n: int = 100, seed: int = 0, tagger: Tagger | None = None,
                   pool: int = 2000, rare_share: float = 0.1, exclude_ids: Iterable[str] | None = None,
                   distinct: bool = False) -> Dataset:
    """A stratified sample of `n` rows to label.

    Rows are stratified by length (quartiles) so short and long texts are both represented. With a
    `tagger`, a pool of rows is pre-tagged first and, for every yes/no question, up to
    `rare_share * n` rows the model thinks are "yes" are included, so rare positives are not missed.

    `exclude_ids` leaves out those rows and every row with the same text (e.g. the teacher sample,
    when drawing a second sample to fine-tune on). `distinct` keeps one row per distinct text.
    """
    rng = random.Random(seed)
    texts = ds.texts
    key = [t.strip().casefold() for t in texts]
    excluded = set(exclude_ids or ())
    banned = {key[i] for i, rid in enumerate(ds.ids) if rid in excluded}
    candidates, seen = [], set()
    for i, t in enumerate(texts):
        if not t or ds.ids[i] in excluded or key[i] in banned or (distinct and key[i] in seen):
            continue
        seen.add(key[i])
        candidates.append(i)
    if not candidates:
        raise DataError("no non-empty texts to sample from" + (" after exclusions" if excluded else ""))
    n = min(n, len(candidates))
    chosen: list[int] = []
    if tagger is not None:
        pool_idx = sorted(rng.sample(candidates, min(pool, len(candidates))))
        sub = ds.subset(pool_idx)
        preds = tagger.predict_raw(sub.texts, sub.contexts(tagger.context_fields_for(sub)))
        quota = max(1, math.ceil(rare_share * n))
        for a in spec.attributes:
            if a.type != "yes_no":
                continue
            yes_rows = [pool_idx[j] for j, p in enumerate(preds)
                        if p is not None and p.answers[a.id][YES] >= 0.5 and pool_idx[j] not in chosen]
            rng.shuffle(yes_rows)
            for i in yes_rows[:quota]:
                if len(chosen) < n:
                    chosen.append(i)
    chosen_set = set(chosen)
    remaining = [i for i in candidates if i not in chosen_set]
    k = n - len(chosen)
    if k > 0:
        lengths = np.array([estimate_tokens(texts[i]) for i in remaining])
        edges = np.quantile(lengths, [0.25, 0.5, 0.75]) if len(lengths) else []
        buckets: dict[int, list[int]] = {}
        for i, length in zip(remaining, lengths, strict=True):
            buckets.setdefault(int(np.searchsorted(edges, length, side="right")), []).append(i)
        # proportional allocation, largest remainder
        sizes = {b: len(v) for b, v in buckets.items()}
        total = sum(sizes.values())
        alloc = {b: k * s / total for b, s in sizes.items()}
        take = {b: int(math.floor(x)) for b, x in alloc.items()}
        for b in sorted(alloc, key=lambda b: alloc[b] - take[b], reverse=True)[: k - sum(take.values())]:
            take[b] += 1
        for b, members in sorted(buckets.items()):
            chosen += rng.sample(members, min(take[b], len(members)))
    return ds.subset(sorted(chosen))


def read_ids(path: str | Path) -> list[str]:
    """Row ids from a labels JSONL (`{"id": ...}` per line) or a CSV/XLSX with an `id` column."""
    p = Path(path)
    if not p.exists():
        raise DataError(f"file not found: {p}")
    if p.suffix.lower() in (".jsonl", ".json"):
        ids = []
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    ids.append(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError, TypeError) as e:
                    raise DataError(f"{p}:{n}: expected a JSON object with an 'id'") from e
        return ids
    fmt = FORMATS.get(p.suffix.lower())
    if fmt not in ("csv", "tsv", "xlsx", "parquet"):
        raise DataError(f"{p}: expected .jsonl, .csv, .tsv, .xlsx or .parquet")
    df = read_table(p, fmt)
    if "id" not in df.columns:
        raise DataError(f"{p}: no 'id' column; columns are {list(df.columns)}")
    return [str(x) for x in df["id"].dropna()]


def label_template_rows(sample: Dataset, spec: Spec, context_fields: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({"id": sample.ids, "text": sample.texts})
    for c in context_fields:
        df[c] = sample.df[c].values
    for a in spec.attributes:
        df[a.id] = ""
    return df


# ---------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------
_TRUE = {"yes", "y", "true", "t", "1"}
_FALSE = {"no", "n", "false", "f", "0"}
_BLANK = {"", "nan", "none", "null", "unsure", "?", "skip", "n/a"}


def normalize_label(a: Attribute, value: Any) -> str | None:
    """Teacher label -> one of a.values, or None to skip (blank / unsure / unknown)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = ("yes" if value else "no") if isinstance(value, bool) else str(value).strip().lower()
    if s in _BLANK:
        return None
    if a.type == "yes_no":
        if s in _TRUE:
            return "yes"
        if s in _FALSE:
            return "no"
        return None
    vals = a.values
    lower = {v.lower(): v for v in vals}
    if s in lower:
        return lower[s]
    if a.type == "scale" and s.isdigit() and int(s) < len(vals):
        return vals[int(s)]
    return None


def load_labels(path: str | Path, spec: Spec) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Read teacher labels from JSONL ({id, labels:{...}} or flat {id, attr: value}) or CSV/XLSX.

    Returns ({id: {attr: value}}, warnings).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"labels file not found: {p}")
    records: list[dict[str, Any]] = []
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise DataError(f"{p}:{ln}: invalid JSON: {e.msg}") from e
            rec = {"id": obj.get("id")}
            rec.update(obj.get("labels") if isinstance(obj.get("labels"), dict) else
                       {k: v for k, v in obj.items() if k not in ("id", "spec", "text")})
            records.append(rec)
    elif p.suffix.lower() in (".csv", ".xlsx", ".xls", ".tsv"):
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
        elif p.suffix.lower() == ".tsv":
            df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
        else:
            df = pd.read_excel(p, dtype=str, keep_default_na=False)
        records = df.to_dict(orient="records")
    else:
        raise DataError(f"labels must be .jsonl, .csv or .xlsx, got {p.suffix}")
    labels: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    bad: dict[str, int] = {}
    for rec in records:
        rid = rec.get("id")
        if rid is None or str(rid).strip() == "":
            continue
        row: dict[str, str] = {}
        for a in spec.attributes:
            if a.id not in rec:
                continue
            v = normalize_label(a, rec[a.id])
            raw = str(rec[a.id]).strip().lower()
            if v is None and raw not in _BLANK:
                bad[a.id] = bad.get(a.id, 0) + 1
            if v is not None:
                row[a.id] = v
        labels[str(rid)] = row
    for k, c in bad.items():
        warnings.append(f"{k}: {c} label(s) not in {spec.attribute(k).values} were skipped")
    return labels, warnings


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def _softmax_t(logp: np.ndarray, t: float) -> np.ndarray:
    z = logp / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = (0.25, 20.0)) -> float:
    """One temperature minimising negative log-likelihood of the true labels."""
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    idx = np.arange(len(y))

    def nll(t: float) -> float:
        p = _softmax_t(logp, t)
        return float(-np.log(np.clip(p[idx, y], 1e-12, 1.0)).mean())

    res = minimize_scalar(nll, bounds=bounds, method="bounded", options={"xatol": 1e-4})
    t = float(res.x)
    return t if nll(t) <= nll(1.0) else 1.0


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the top answer."""
    if len(y) == 0:
        return 0.0
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def macro_f1(pred: np.ndarray, y: np.ndarray, k: int) -> float:
    f1s = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue  # class absent from labels and predictions
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def choose_threshold(probs: np.ndarray, y: np.ndarray, targets: Targets) -> tuple[float, Status, dict[str, Any]]:
    """Pick the confidence threshold and status from calibrated probabilities.

    A threshold qualifies for a status when, on the rows it auto-accepts, accuracy, coverage and
    balanced accuracy all meet that status's bars. The smallest qualifying threshold (most coverage)
    wins.
    """
    k = probs.shape[1]
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y
    classes = np.unique(y)
    floor = round(1.0 / k, 2)
    grid = sorted({round(x, 2) for x in np.arange(max(0.5, floor), 1.0, 0.01)} | {floor})

    def at(t: float) -> tuple[float, float, int, float]:
        acc_mask = conf >= t
        n_acc = int(acc_mask.sum())
        cov = n_acc / len(y)
        acc = float(correct[acc_mask].mean()) if n_acc else 0.0
        # recall per true class on the accepted rows; an answer with no accepted rows counts as 0,
        # so a question that never confidently gives one of the answers cannot pass
        recalls = []
        for c in classes:
            denom = int((acc_mask & (y == c)).sum())
            recalls.append((correct & acc_mask & (y == c)).sum() / denom if denom else 0.0)
        bal = float(np.mean(recalls))
        return acc, cov, n_acc, bal

    def first(min_acc: float, min_cov: float, min_bal: float) -> float | None:
        for t in grid:  # smallest threshold that meets the bar = the most coverage
            acc, cov, n_acc, bal = at(t)
            if acc >= min_acc and cov >= min_cov and bal >= min_bal and n_acc >= targets.min_accepted:
                return t
        return None

    status: Status
    t = first(targets.trusted_accuracy, targets.trusted_coverage, targets.trusted_balanced)
    if t is not None:
        status = "trusted"
    else:
        t = first(targets.weak_accuracy, targets.weak_coverage, targets.weak_balanced)
        if t is not None:
            status = "weak"
        else:
            status = "failing"
            scored = [(at(x)[0] * at(x)[1], -x) for x in grid]
            t = -max(scored)[1]
    acc, cov, n_acc, bal = at(t)
    return float(t), status, {"accepted_accuracy": round(acc, 4), "coverage": round(cov, 4), "accepted": n_acc,
                              "balanced_accuracy": round(bal, 4)}


# ---------------------------------------------------------------------------------------------
# Calibrate
# ---------------------------------------------------------------------------------------------
@dataclass
class CalibrationReport:
    calibration: Calibration
    disagreements: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        rows = []
        for k, v in self.calibration.attributes.items():
            m = v.metrics
            rows.append({"attribute": k, "status": v.status, "n": m.get("n"), "accuracy": m.get("accuracy"),
                         "macro_f1": m.get("macro_f1"), "ece_before": m.get("ece_before"),
                         "ece_after": m.get("ece_after"), "temperature": round(v.temperature, 3),
                         "threshold": v.threshold, "coverage": m.get("coverage"),
                         "accepted_accuracy": m.get("accepted_accuracy"),
                         "balanced_accuracy": m.get("balanced_accuracy")})
        return pd.DataFrame(rows)


def calibrate(tagger: Tagger, ds: Dataset, labels: str | Path | dict[str, dict[str, str]],
              out: str | Path | None = None, targets: Targets | None = None,
              disagreements_out: str | Path | None = None) -> CalibrationReport:
    """Measure the tagger's raw answers against teacher labels and fit calibration per question."""
    spec = tagger.spec
    targets = targets or Targets()
    warnings: list[str] = []
    if not isinstance(labels, dict):
        labels, w = load_labels(labels, spec)
        warnings += w
    pos = {rid: i for i, rid in enumerate(ds.ids)}
    ids = [rid for rid in labels if rid in pos]
    unknown = len(labels) - len(ids)
    if unknown:
        warnings.append(f"{unknown} labelled id(s) are not in the data and were ignored")
    if not ids:
        raise DataError("none of the labelled ids are in the data: check --id-col matches the labels' id")
    sub = ds.subset([pos[r] for r in ids])
    preds = tagger.predict_raw(sub.texts, sub.contexts(tagger.context_fields_for(sub)))

    cal = Calibration(spec=spec.spec, spec_hash=spec.hash(), backend=tagger.backend.info(), n_labels=len(ids),
                      targets=targets)
    dis_rows: list[dict[str, Any]] = []
    texts = sub.texts
    for a in spec.attributes:
        vals = a.values
        rows = [(j, labels[rid][a.id]) for j, rid in enumerate(ids)
                if a.id in labels[rid] and preds[j] is not None]
        if not rows:
            cal.attributes[a.id] = AttrCalibration(threshold=spec.review_threshold, status="uncalibrated",
                                                   metrics={"n": 0})
            warnings.append(f"{a.id}: no labels, left uncalibrated")
            continue
        P = np.array([[preds[j].answers[a.id][v] for v in vals] for j, _ in rows], dtype=float)
        y = np.array([vals.index(lbl) for _, lbl in rows])
        n = len(y)
        class_counts = {v: int((y == i).sum()) for i, v in enumerate(vals)}
        t = fit_temperature(P, y) if n >= 10 else 1.0
        if n < 10:
            warnings.append(f"{a.id}: only {n} labels; temperature not fitted (need >= 10)")
        Pc = _softmax_t(np.log(np.clip(P, 1e-9, 1.0)), t)
        thr, status, sel = choose_threshold(Pc, y, targets)
        pred_raw = P.argmax(axis=1)
        metrics = {
            "n": n,
            "class_counts": class_counts,
            "accuracy": round(float((pred_raw == y).mean()), 4),
            "macro_f1": round(macro_f1(pred_raw, y, len(vals)), 4),
            "ece_before": round(ece(P, y), 4),
            "ece_after": round(ece(Pc, y), 4),
            **sel,
        }
        if a.type == "yes_no":
            minority = min(class_counts.values())
            if minority < 10:
                warnings.append(f"{a.id}: only {minority} '{vals[int(np.argmin(list(class_counts.values())))]}' "
                                "labels; metrics are noisy. Label more (teacher-sample oversamples rare yes "
                                "when given --pre-tag).")
        cal.attributes[a.id] = AttrCalibration(temperature=round(t, 4), threshold=thr, status=status,
                                               metrics=metrics)
        for (j, lbl), probs in zip(rows, Pc, strict=True):
            top = int(probs.argmax())
            if vals[top] != lbl:
                accepted = probs[top] >= thr
                dis_rows.append({"id": ids[j], "attribute": a.id, "teacher": lbl,
                                 "model": vals[top] if accepted or a.type != "yes_no" else UNSURE,
                                 "model_top": vals[top], "p": round(float(probs[top]), 4),
                                 "accepted": bool(accepted), "text": texts[j]})
    dis = pd.DataFrame(dis_rows, columns=["id", "attribute", "teacher", "model", "model_top", "p", "accepted",
                                          "text"])
    if out is not None:
        cal.save(out)
    if disagreements_out is not None:
        dis.to_csv(disagreements_out, index=False)
    return CalibrationReport(cal, dis, warnings)
