import json

import numpy as np
import pandas as pd
import pytest

from lattice import Dataset, Spec, Tagger, calibrate, teacher_sample
from lattice.backends.fake import FakeBackend
from lattice.calibrate import (
    Calibration,
    Targets,
    choose_threshold,
    ece,
    fit_temperature,
    load_labels,
    macro_f1,
    normalize_label,
)
from lattice.lint import estimate_runtime, lint_spec

from .conftest import EXAMPLES


def test_fit_temperature_recovers_known_t():
    rng = np.random.default_rng(0)
    n, true_t = 4000, 2.5
    logits = rng.normal(0, 3, size=(n, 2))
    calibrated = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(2, p=p) for p in calibrated])
    over = np.exp(logits / (1 / true_t)) / np.exp(logits / (1 / true_t)).sum(1, keepdims=True)  # sharpened
    t = fit_temperature(over, y)
    assert t == pytest.approx(true_t, rel=0.1)
    assert ece(calibrated, y) < ece(over, y)


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(np.array([0, 0, 1, 1]), y, 2) == 1.0
    assert macro_f1(np.array([0, 0, 0, 0]), y, 2) == pytest.approx((2 / 3 + 0) / 2)
    assert ece(np.array([[1.0, 0.0]]), np.array([0])) == 0.0


def _rows(spec_rows):
    """(confidence, true class, predicted class) triples -> (probs, y) for 2 classes."""
    probs, y = [], []
    for conf, true, pred in spec_rows:
        p = [conf, 1 - conf] if pred == 0 else [1 - conf, conf]
        probs.append(p)
        y.append(true)
    return np.array(probs), np.array(y)


def test_choose_threshold_statuses():
    t = Targets()
    # balanced, confident and right on 70% of rows; unsure coin-flips on the rest -> trusted
    p, y = _rows([(0.95, 0, 0)] * 34 + [(0.95, 1, 1)] * 34 + [(0.95, 0, 1)] * 2 + [(0.6, 0, 0), (0.6, 1, 0)] * 15)
    thr, status, m = choose_threshold(p, y, t)
    assert status == "trusted" and thr > 0.6 and m["coverage"] == 0.7 and m["accepted_accuracy"] > 0.9
    assert m["balanced_accuracy"] >= 0.75
    # 85% accurate when confident, 40% coverage -> weak
    p, y = _rows([(0.95, 0, 0)] * 17 + [(0.95, 1, 1)] * 17 + [(0.95, 0, 1)] * 6 + [(0.6, 0, 0), (0.6, 1, 0)] * 30)
    assert choose_threshold(p, y, t)[1] == "weak"
    p, y = _rows([(0.9, 0, 0)] * 50 + [(0.9, 1, 0)] * 50)
    assert choose_threshold(p, y, t)[1] == "failing"


def test_always_no_is_not_trusted():
    """M0 finding: a rare-yes question that always answers 'no' has high accuracy but finds nothing."""
    p, y = _rows([(0.95, 0, 0)] * 92 + [(0.95, 1, 0)] * 8)
    thr, status, m = choose_threshold(p, y, Targets())
    assert m["accepted_accuracy"] == 0.92 and m["balanced_accuracy"] == 0.5
    assert status == "failing"


def test_normalize_and_load_labels(spec, tmp_path):
    a, c, s = spec.attribute("is_bug"), spec.attribute("request_type"), spec.attribute("urgency")
    assert [normalize_label(a, v) for v in ("Yes", "n", True, 0, "unsure", "", None, "maybe")] == \
        ["yes", "no", "yes", "no", None, None, None, None]
    assert normalize_label(c, "Bug_Fix") == "bug_fix"
    assert normalize_label(s, "2") == "high" and normalize_label(s, "medium") == "medium"
    p = tmp_path / "l.jsonl"
    p.write_text("\n".join([json.dumps({"id": "1", "labels": {"is_bug": "yes", "urgency": "low"}}),
                            json.dumps({"id": 2, "is_bug": "no", "request_type": "weird"}), ""]))
    labels, warns = load_labels(p, spec)
    assert labels == {"1": {"is_bug": "yes", "urgency": "low"}, "2": {"is_bug": "no"}}
    assert any("request_type" in w for w in warns)
    pd.DataFrame({"id": ["1"], "is_bug": ["y"], "text": ["x"]}).to_csv(tmp_path / "l.csv", index=False)
    assert load_labels(tmp_path / "l.csv", spec)[0] == {"1": {"is_bug": "yes"}}


def test_teacher_sample(spec):
    texts = [("broken " if i % 20 == 0 else "") + "word " * (i % 50 + 1) for i in range(500)] + [""] * 5
    ds = Dataset.from_texts(texts)
    s1 = teacher_sample(ds, spec, n=60, seed=3)
    assert len(s1) == 60 and s1.ids == teacher_sample(ds, spec, n=60, seed=3).ids
    assert all(t for t in s1.texts)  # empty texts never sampled
    lengths = [len(t) for t in s1.texts]
    assert min(lengths) < 40 and max(lengths) > 150  # both short and long represented
    tagger = Tagger(spec, backend=FakeBackend(keywords={"is_bug": ["broken"]}))
    s2 = teacher_sample(ds, spec, n=60, seed=3, tagger=tagger)
    assert sum("broken" in t for t in s2.texts) >= sum("broken" in t for t in s1.texts)
    assert sum("broken" in t for t in s2.texts) >= 6


def test_calibrate_examples_end_to_end(tmp_path):
    spec = Spec.load(EXAMPLES / "reviews" / "reviews-v1.yaml")
    ds = Dataset.load(EXAMPLES / "reviews" / "reviews.csv", text_col="review", id_col="review_id")
    tagger = Tagger(spec, backend="fake")
    rep = calibrate(tagger, ds, EXAMPLES / "reviews" / "teacher_labels.jsonl", out=tmp_path / "c.json",
                    disagreements_out=tmp_path / "d.csv")
    cal = Calibration.load(tmp_path / "c.json")
    assert cal.spec_hash == spec.hash() and cal.n_labels == 120
    assert set(cal.attributes) == set(spec.attribute_ids)
    assert {a.status for a in cal.attributes.values()} <= {"trusted", "weak", "failing"}
    assert cal.attributes["mentions_delivery"].status == "trusted"
    assert len(rep.table()) == len(spec.attributes)
    assert (tmp_path / "d.csv").exists() and cal.hash() == Calibration.load(tmp_path / "c.json").hash()
    calibrated = Tagger(spec, calibration=cal, backend="fake")
    assert calibrated.post.params["mentions_delivery"][0] == cal.attributes["mentions_delivery"].temperature


def test_calibrate_unknown_ids(spec, tagger):
    from lattice.data import DataError

    with pytest.raises(DataError, match="none of the labelled ids"):
        calibrate(tagger, Dataset.from_texts(["a"]), {"zzz": {"is_bug": "yes"}})


# ---- lint ------------------------------------------------------------------------------------------
def _spec(**attr):
    base = {"id": "a1", "type": "yes_no", "question": "The text mentions a refund."}
    base.update(attr)
    return Spec.from_dict({"spec": "t", "attributes": [base]})


def codes(spec, level=None, **kw):
    return {i.code for i in lint_spec(spec, **kw) if level is None or i.level == level}


@pytest.mark.parametrize("attr, code, level", [
    ({"question": "The text reports a bug and/or a missing feature."}, "L101", "warning"),
    ({"question": "The problem would affect a wider set of customers."}, "L102", "warning"),
    ({"question": "Is the customer angry?"}, "L103", "info"),
    ({"type": "choice", "question": "Which option fits?", "options": {"q1": "x", "q2": "y", "other": "z"}},
     "L104", "warning"),
    ({"type": "choice", "question": "Which department?", "options": {"billing": "x", "tech": "y"}},
     "L105", "warning"),
    ({"type": "choice", "question": "Which department?",
      "options": {f"opt_name_{c}": "d" for c in "abcdefghi"} | {"other": "x"}}, "L106", "warning"),
    ({"question": "The text " + "really " * 200 + "says so."}, "L107", "warning"),
    ({"question": "Refund."}, "L108", "warning"),
    ({"examples": [{"text": "x", "answer": "maybe"}]}, "L201", "error"),
    ({"depends_on": "nope"}, "L202", "error"),
])
def test_lint_rules(attr, code, level):
    assert code in codes(_spec(**attr), level)


def test_lint_count_grounding_and_threshold():
    s = _spec()
    assert "L109" in codes(s, "info")
    many = Spec.from_dict({"spec": "t", "attributes": [
        {"id": f"a{i}", "type": "yes_no", "question": f"The text mentions topic {i}."} for i in range(16)]})
    assert "L109" in codes(many, "warning")
    assert "L111" in codes(s, "info", sample_texts=["nothing relevant here", "still nothing"])
    assert "L111" not in codes(s, sample_texts=["a refund please", "refund now", "refunds!"])
    low = Spec.from_dict({"spec": "t", "review_threshold": 0.3, "attributes": [
        {"id": "a1", "type": "yes_no", "question": "The text mentions a refund."}]})
    assert "L110" in codes(low, "warning")


def test_estimate_runtime(spec):
    est = estimate_runtime(spec, 5000)
    assert est["cpu_low_s"] < est["cpu_high_s"] and est["gpu_high_s"] < est["cpu_low_s"]


def test_teacher_sample_excludes_rows_and_their_texts(spec, tmp_path):
    from lattice.calibrate import read_ids

    texts = [f"text {i % 40}" for i in range(200)]  # 40 distinct texts, each 5 times
    ds = Dataset.from_texts(texts)
    first = teacher_sample(ds, spec, n=10, seed=1)
    labels = tmp_path / "teacher_labels.jsonl"
    labels.write_text("".join(json.dumps({"id": i, "labels": {}}) + "\n" for i in first.ids))
    csv = tmp_path / "teacher_sample.csv"
    pd.DataFrame({"id": first.ids, "text": first.texts}).to_csv(csv, index=False)
    assert read_ids(labels) == read_ids(csv) == first.ids
    second = teacher_sample(ds, spec, n=100, seed=2, exclude_ids=read_ids(labels), distinct=True)
    banned = set(first.texts)
    assert not set(second.ids) & set(first.ids) and not set(second.texts) & banned
    assert len(second) == len(set(second.texts)) == 40 - len(banned)  # one row per remaining text
