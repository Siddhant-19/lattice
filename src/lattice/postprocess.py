"""Turn raw backend probabilities into final answers: temperature, thresholds, derived rules,
review flags."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lattice.backends.base import Prediction
from lattice.expr import compile_expr
from lattice.spec import UNSURE, YES, Spec

if TYPE_CHECKING:
    from lattice.calibrate import Calibration

EPS = 1e-9


def apply_temperature(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """softmax(log p / T). T > 1 softens over-confident answers, T < 1 sharpens."""
    if temperature == 1.0:
        return dict(probs)
    logits = {k: math.log(max(p, EPS)) / temperature for k, p in probs.items()}
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


def aggregate_chunks(preds: list[Prediction], spec: Spec) -> Prediction:
    """Combine a long text's chunk predictions.

    yes_no: the chunk most confident in "yes" wins (yes if any chunk says yes);
    choice/scale: probabilities are averaged.
    """
    if len(preds) == 1:
        return preds[0]
    answers: dict[str, dict[str, float]] = {}
    for a in spec.attributes:
        per = [p.answers[a.id] for p in preds]
        if a.type == "yes_no":
            p_yes = max(x["yes"] for x in per)
            answers[a.id] = {"yes": p_yes, "no": 1.0 - p_yes}
        else:
            answers[a.id] = {v: sum(x[v] for x in per) / len(per) for v in a.values}
    return Prediction(answers=answers, truncated=any(p.truncated for p in preds), model=preds[0].model,
                      meta={"chunks": len(preds)})


@dataclass
class AttrResult:
    value: str
    p: float
    probs: dict[str, float]
    low_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "p": round(self.p, 4)}


@dataclass
class TagResult:
    id: str | None
    attributes: dict[str, AttrResult]
    derived: dict[str, str] = field(default_factory=dict)
    needs_review: bool = False
    review_reasons: list[str] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {k: v.to_dict() for k, v in self.attributes.items()}
        out.update({k: {"value": v} for k, v in self.derived.items()})
        out["needs_review"] = self.needs_review
        out["review_reasons"] = list(self.review_reasons)
        return out

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for k, v in self.attributes.items():
            row[f"attr_{k}"] = v.value
            row[f"attr_{k}_p"] = round(v.p, 4)
        for k, v in self.derived.items():
            row[f"attr_{k}"] = v
        row["needs_review"] = self.needs_review
        row["review_reasons"] = ";".join(self.review_reasons)
        return row


def output_columns(spec: Spec) -> list[str]:
    cols: list[str] = []
    for a in spec.attributes:
        cols += [f"attr_{a.id}", f"attr_{a.id}_p"]
    cols += [f"attr_{d.id}" for d in spec.derived]
    return [*cols, "needs_review", "review_reasons"]


class PostProcessor:
    """Applies a spec's calibration and rules to raw predictions. Cheap; build once per Tagger."""

    def __init__(self, spec: Spec, calibration: Calibration | None = None):
        self.spec = spec
        self.calibration = calibration
        known = set(spec.attribute_ids)
        self.derived = []
        for d in spec.derived:
            expr = compile_expr(d.rule, allowed_names=known)
            self.derived.append((d.id, expr))
            known.add(d.id)
        self.params: dict[str, tuple[float, float, str]] = {}
        for a in spec.attributes:
            t, thr, status = 1.0, spec.review_threshold, "uncalibrated"
            if calibration is not None and a.id in calibration.attributes:
                c = calibration.attributes[a.id]
                t, thr, status = c.temperature, c.threshold, c.status
            self.params[a.id] = (t, thr, status)

    def calibrated_probs(self, pred: Prediction) -> dict[str, dict[str, float]]:
        return {a.id: apply_temperature(pred.answers[a.id], self.params[a.id][0]) for a in self.spec.attributes}

    def finalize(self, pred: Prediction | None, row_id: str | None = None) -> TagResult:
        if pred is None:  # empty text: nothing to read
            attrs = {a.id: AttrResult(UNSURE, 0.0, {}, True) for a in self.spec.attributes}
            derived = {d_id: UNSURE for d_id, _ in self.derived}
            return TagResult(row_id, attrs, derived, True, ["empty_text"])
        reasons: list[str] = []
        attrs: dict[str, AttrResult] = {}
        probs_all = self.calibrated_probs(pred)
        for a in self.spec.attributes:
            _, thr, status = self.params[a.id]
            probs = probs_all[a.id]
            top = max(a.values, key=lambda v: probs[v])  # ties -> first in spec order
            p = probs[top]
            low = p < thr
            value = UNSURE if (low and a.type == "yes_no") else top
            attrs[a.id] = AttrResult(value, p, probs, low)
            if low:
                reasons.append(f"{a.id}:low_confidence")
            if status == "failing":
                reasons.append(f"{a.id}:failing_question")
        values: dict[str, Any] = {k: v.value for k, v in attrs.items()}
        derived: dict[str, str] = {}
        for d_id, expr in self.derived:
            if any(values.get(n) == UNSURE for n in expr.names):
                derived[d_id] = UNSURE
            else:
                derived[d_id] = YES if expr(values) else "no"
            values[d_id] = derived[d_id]
        if pred.truncated:
            reasons.append("text_truncated")
        return TagResult(row_id, attrs, derived, bool(reasons), reasons, pred.truncated)
