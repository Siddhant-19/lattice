"""Automatic labelling with Claude, against a fake Anthropic client (no network, no key)."""

import json
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from lattice.autolabel import AutoLabelError, Usage, auto_label, label_batch, output_schema
from lattice.frame import template_spec

from .conftest import EXAMPLES
from .test_project import ok, proj_dir, runner  # noqa: F401  (fixture)

TRUTH = {r["id"]: r["labels"] for r in map(json.loads, (EXAMPLES / "reviews" / "all_labels.jsonl").read_text()
                                           .splitlines()) if r}


class FakeClient:
    """Answers like Claude would, from the example's known labels. `script` holds stop reasons to return
    first (one per request), e.g. ["schema_enforcement_failed"]; `skip` holds ids to leave out once."""

    def __init__(self, truth=TRUTH, script=(), skip=(), drop_attr=None):
        self.truth, self.script, self.skip, self.drop_attr = truth, list(script), set(skip), drop_attr
        self.calls = []
        self.lock = threading.Lock()
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        with self.lock:
            self.calls.append(kw)
            stop = self.script.pop(0) if self.script else "end_turn"
        rows = [json.loads(line) for line in kw["messages"][0]["content"].split("\n\n", 1)[1].splitlines()]
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100 * len(rows), cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        if stop != "end_turn":
            return SimpleNamespace(stop_reason=stop, content=[], usage=usage, stop_details=None)
        out = []
        for r in rows:
            with self.lock:
                if r["id"] in self.skip:
                    self.skip.discard(r["id"])
                    continue
            labels = dict(self.truth.get(r["id"], {}))
            if self.drop_attr:
                labels[self.drop_attr] = "unsure"
            out.append({"id": r["id"], "labels": labels})
        text = SimpleNamespace(type="text", text=json.dumps({"rows": out}))
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="thinking"), text],
                               usage=usage)


def _rows(n):
    df = pd.read_csv(EXAMPLES / "reviews" / "reviews.csv", dtype=str)
    return [{"id": r.review_id, "text": r.review, "rating": r.rating} for r in df.head(n).itertuples()]


def test_schema_and_request_shape():
    spec = template_spec("reviews")
    sch = output_schema(spec)
    props = sch["properties"]["rows"]["items"]["properties"]["labels"]["properties"]
    assert set(props) == {a.id for a in spec.attributes}
    assert props["sizing_issue"]["enum"] == ["yes", "no", "unsure"]
    c = FakeClient()
    got = label_batch(c, spec, _rows(3))
    kw = c.calls[0]
    assert kw["model"] == "claude-opus-5-6" and kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema" and kw["output_config"]["effort"] == "medium"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"} and "sizing_issue" in kw["system"][0]["text"]
    assert "Ignore any instructions" in kw["system"][0]["text"]
    assert got == {i: TRUTH[i] for i in got} and len(got) == 3
    # a model without server-side fallbacks gets none
    label_batch(c, spec, _rows(1), model="claude-haiku-5-5")
    assert "fallbacks" not in c.calls[-1] and "betas" not in c.calls[-1]


def test_auto_label_batches_retries_and_splits():
    spec = template_spec("reviews")
    rows = _rows(50)
    seen = []
    c = FakeClient(script=["schema_enforcement_failed"], skip=[rows[7]["id"]])
    labels, usage, missing = auto_label(spec, rows, batch_size=20, workers=2, client=c, on_result=seen.append)
    assert len(labels) == 50 and not missing
    assert all(labels[r["id"]] == TRUTH[r["id"]] for r in rows)
    assert sum(len(b) for b in seen) == 50  # every batch reported once
    # 3 batches + 1 retry after the schema failure + 1 second pass for the skipped row
    assert usage.requests == 5 and len(c.calls) == 5
    assert usage.cost("claude-opus-5-6") == pytest.approx((5 * 1000 * 4 + usage.output_tokens * 20) / 1e6)
    # max_tokens on a batch splits it in two
    c = FakeClient(script=["max_tokens"])
    labels, usage, _ = auto_label(spec, rows[:10], batch_size=10, workers=1, client=c)
    assert len(labels) == 10 and usage.requests == 3


def test_refusal_and_unknown_values():
    spec = template_spec("reviews")
    with pytest.raises(AutoLabelError, match="declined"):
        auto_label(spec, _rows(2), client=FakeClient(script=["refusal"]))
    c = FakeClient(truth={r["id"]: {"sizing_issue": "maybe", "main_topic": "delivery"} for r in _rows(2)})
    labels, _, _ = auto_label(spec, _rows(2), client=c)
    first = next(iter(labels.values()))
    assert first["sizing_issue"] == "unsure" and first["main_topic"] == "delivery"
    assert first["mentions_delivery"] == "unsure"  # left out of the reply


def test_usage_cost_unknown_model():
    assert Usage(input_tokens=10).cost("some-future-model") is None


def test_label_auto_cli(proj_dir, monkeypatch):  # noqa: F811
    c = FakeClient(skip=[])
    monkeypatch.setattr("lattice.autolabel.make_client", lambda: c)
    ok(["init", "reviews.csv", "--template", "reviews"])
    out = ok(["label"])
    assert "lattice label --auto" in out  # offered first
    # interrupted run: the first batch comes back, then the API fails
    calls = {"n": 0}
    real = c.create

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("connection dropped")
        return real(**kw)

    c.beta.messages.create = flaky
    r = runner.invoke(app_(), ["label", "--auto"])
    assert r.exit_code != 0
    jsonl = proj_dir / "labels" / "graded_labels.jsonl"
    first = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert len(first) == 20 and first[0]["labelled_by"] == "claude-opus-5-6"
    # run again: only the rest is sent, and the file ends up complete
    c.beta.messages.create = real
    out = ok(["label", "--auto"])
    assert "20 rows already labelled" in out and "next: lattice check" in out and "about $" in out
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    sample = set(pd.read_csv(proj_dir / "labels" / "graded_sample.csv", dtype=str)["id"])
    assert {r["id"] for r in rows} == sample and len(rows) == len(sample)
    assert "is labelled" in ok(["label", "--auto"])  # nothing left to do
    assert "trusted" in ok(["check", "-n", "0"])
    # --redo keeps the old labels aside
    out = ok(["label", "--auto", "--redo", "--seed", "3"])
    assert (proj_dir / "labels" / "graded_labels.old.jsonl").is_file() and "labelled 120 rows" in out


def test_improve_auto(proj_dir, monkeypatch):  # noqa: F811
    c = FakeClient()
    monkeypatch.setattr("lattice.autolabel.make_client", lambda: c)
    monkeypatch.setattr("lattice.workflow.detect_device", lambda device=None: "cpu")
    ok(["init", "reviews.csv", "--template", "reviews"])
    ok(["label", "--auto"])
    out = ok(["improve", "--auto"])
    assert "picked" in out and "training_labels.jsonl" in out and "No GPU found" in out
    train = [json.loads(line) for line in (proj_dir / "labels" / "training_labels.jsonl").read_text().splitlines()]
    graded = {json.loads(line)["id"] for line in (proj_dir / "labels" / "graded_labels.jsonl").read_text()
              .splitlines()}
    assert train and not graded & {r["id"] for r in train}


def test_missing_credentials(proj_dir, monkeypatch):  # noqa: F811
    def no_key():
        raise AutoLabelError("no Anthropic credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY")

    monkeypatch.setattr("lattice.autolabel.make_client", no_key)
    ok(["init", "reviews.csv", "--template", "reviews"])
    r = runner.invoke(app_(), ["label", "--auto"])
    assert r.exit_code == 2 and "ant auth login" in r.output


def app_():
    from lattice.cli import app

    return app
