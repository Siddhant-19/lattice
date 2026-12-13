import json

import pandas as pd
import pytest

from lattice import Dataset, Tagger
from lattice.backends.fake import FakeBackend
from lattice.calibrate import AttrCalibration, Calibration
from lattice.postprocess import output_columns
from lattice.runner import RunError, run
from lattice.tagger import CalibrationMismatch


def test_tag_shape(tagger):
    r = tagger.tag("Checkout is broken for everyone", context={"rating": 1})
    assert set(r) == {"is_bug", "mentions_many", "single_order", "request_type", "urgency", "systemic",
                      "needs_review", "review_reasons"}
    assert r["is_bug"]["value"] == "yes"
    assert 0 <= r["is_bug"]["p"] <= 1
    assert len(tagger.tag_many(["a b c", "broken"])) == 2


def test_dedup_and_empty(tagger, fake, texts):
    res = tagger.tag_texts(texts)
    assert fake.states_seen == 4  # 6 texts, 1 duplicate, 1 empty
    assert res[0].to_row() == res[4].to_row()
    assert res[3].review_reasons == ["empty_text"]


def test_context_changes_state(spec):
    seen = []

    class Spy(FakeBackend):
        def predict(self, states, spec):
            seen.extend(states)
            return super().predict(states, spec)

    t = Tagger(spec, backend=Spy())
    t.tag("hello", context={"rating": 4, "ignored": "x"})
    assert seen == ["Rating: 4\n\nText: hello"]  # only the spec's context_fields


def test_chunking(spec):
    seen = []

    class Spy(FakeBackend):
        def predict(self, states, spec):
            seen.extend(states)
            return super().predict(states, spec)

    s = spec.model_copy(update={"long_text": "chunk", "context_fields": []})
    t = Tagger(s, backend=Spy())
    long = " ".join(f"The weather is fine on day {i}." for i in range(300)) + " Checkout is broken."
    r = t.tag(long)
    assert len(seen) > 2
    assert r["is_bug"]["value"] == "yes"  # found in the last chunk only


def test_calibration_mismatch(spec, fake):
    cal = Calibration(spec="other", spec_hash="deadbeef")
    with pytest.raises(CalibrationMismatch):
        Tagger(spec, calibration=cal, backend=fake)
    Tagger(spec, calibration=cal, backend=fake, allow_mismatch=True)


def test_preview(tagger, csv_file):
    df = tagger.preview(csv_file, n=3)
    assert len(df) == 3 and "attr_is_bug" in df.columns and df["id"].tolist() == ["0", "1", "2"]


# ---- runner ---------------------------------------------------------------------------------------
def test_run_output(tagger, csv_file, tmp_path):
    ds = Dataset.load(csv_file, id_col="tid")
    out = tmp_path / "out.csv"
    res = run(tagger, ds, out, progress=False)
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["tid", "rating", "text", *output_columns(tagger.spec)]
    assert df["tid"].tolist() == ds.ids
    assert res.rows == 6 and res.processed == 6 and res.resumed == 0
    assert not (tmp_path / "out.csv.lattice").exists()
    m = json.loads(res.manifest.read_text())
    assert m["spec_hash"] == tagger.spec.hash()
    assert m["counts"]["empty_texts"] == 1
    assert m["backend"]["backend"] == "fake"
    assert any("no calibration" in w for w in m["warnings"])


def test_resume_after_crash_matches_clean_run(spec, tmp_path):
    texts = [f"text number {i} is broken" if i % 3 else f"all good {i}" for i in range(57)]
    ds = Dataset.from_texts(texts, ids=[f"id{i}" for i in range(57)])
    clean = tmp_path / "clean.csv"
    run(Tagger(spec, backend=FakeBackend()), ds, clean, progress=False, checkpoint_every=10)

    out = tmp_path / "out.csv"
    crashing = Tagger(spec, backend=FakeBackend(fail_after_calls=3))
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(crashing, ds, out, progress=False, checkpoint_every=10)
    assert len(list((tmp_path / "out.csv.lattice").glob("part-*.parquet"))) == 3
    backend = FakeBackend()
    res = run(Tagger(spec, backend=backend), ds, out, progress=False, checkpoint_every=10)
    assert res.resumed == 30 and res.processed == 27
    assert backend.states_seen == 27
    assert out.read_bytes() == clean.read_bytes()


def test_checkpoint_from_other_spec_is_refused(spec, tmp_path):
    ds = Dataset.from_texts([f"t{i}" for i in range(20)])
    out = tmp_path / "o.csv"
    with pytest.raises(RuntimeError):
        run(Tagger(spec, backend=FakeBackend(fail_after_calls=1)), ds, out, progress=False, checkpoint_every=5)
    other = spec.model_copy(update={"review_threshold": 0.9})
    with pytest.raises(RunError, match="different spec"):
        run(Tagger(other, backend=FakeBackend()), ds, out, progress=False)
    res = run(Tagger(other, backend=FakeBackend()), ds, out, progress=False, resume=False)
    assert res.resumed == 0 and res.rows == 20


def test_failing_gate(spec, tmp_path):
    cal = Calibration(spec=spec.spec, spec_hash=spec.hash(), attributes={
        a: AttrCalibration(threshold=0.7, status="failing" if a == "is_bug" else "trusted")
        for a in spec.attribute_ids})
    t = Tagger(spec, calibration=cal, backend=FakeBackend())
    ds = Dataset.from_texts(["x", "y"])
    with pytest.raises(RunError, match="failed calibration"):
        run(t, ds, tmp_path / "o.csv", progress=False)
    res = run(t, ds, tmp_path / "o.csv", progress=False, force=True)
    assert res.needs_review == 2


@pytest.mark.parametrize("fmt", ["jsonl", "xlsx", "parquet", "tsv"])
def test_output_formats(tagger, csv_file, tmp_path, fmt):
    from lattice.output import read_output

    out = tmp_path / f"o.{fmt}"
    run(tagger, Dataset.load(csv_file), out, progress=False)
    df = read_output(out)
    assert len(df) == 6 and df["needs_review"].dtype == bool


def test_retagging_output_replaces_columns(tagger, csv_file, tmp_path):
    first = tmp_path / "a.csv"
    run(tagger, Dataset.load(csv_file), first, progress=False)
    second = tmp_path / "b.csv"
    run(tagger, Dataset.load(first, text_col="text"), second, progress=False)
    cols = pd.read_csv(second).columns.tolist()
    assert cols.count("attr_is_bug") == 1


def test_5k_rows_end_to_end(spec, tmp_path):
    """M1 exit criterion: a 5,000-row file is enriched end to end (with the fake backend)."""
    n = 5000
    df = pd.DataFrame({"id": [f"r{i}" for i in range(n)], "rating": [i % 5 + 1 for i in range(n)],
                       "text": [f"order {i % 97} is broken for everyone" if i % 2 else f"nice product {i % 13}"
                                for i in range(n)]})
    src = tmp_path / "big.csv"
    df.to_csv(src, index=False)
    backend = FakeBackend()
    res = run(Tagger(spec, backend=backend), Dataset.load(src, id_col="id"), tmp_path / "big_out.csv",
              progress=False)
    assert res.rows == n
    assert backend.states_seen < n  # duplicates processed once
    out = pd.read_csv(tmp_path / "big_out.csv")
    assert out["id"].tolist() == df["id"].tolist()
