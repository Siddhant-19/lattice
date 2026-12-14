import json
import shutil

import pandas as pd
import pytest
from typer.testing import CliRunner

from lattice.cli import app
from lattice.finetune import export_finetune, spec_with_checkpoint
from lattice.output import attribute_columns, filter_rows, summary

from .conftest import EXAMPLES

runner = CliRunner()


def _out_df():
    return pd.DataFrame({
        "id": ["1", "2", "3", "4"], "rating": ["5", "4", "1", ""],
        "attr_sizing_issue": ["yes", "yes", "no", "unsure"], "attr_sizing_issue_p": [0.9, 0.8, 0.9, 0.5],
        "attr_delivery": ["yes", "no", "no", "yes"], "attr_delivery_p": [0.9, 0.9, 0.9, 0.9],
        "attr_topic": ["size", "size", "other", "other"], "attr_topic_p": [0.5, 0.5, 0.5, 0.5],
        "needs_review": [False, False, True, True], "review_reasons": ["", "", "x", "y"],
    })


def test_summary_and_filter():
    df = _out_df()
    assert attribute_columns(df) == ["attr_sizing_issue", "attr_delivery", "attr_topic"]
    s = summary(df)
    assert s["rows"] == 4 and s["needs_review"] == {"count": 2, "share": 0.5}
    assert s["attributes"]["sizing_issue"]["counts"] == {"yes": 2, "no": 1, "unsure": 1}
    assert s["attributes"]["sizing_issue"]["unsure_rate"] == 0.25
    assert s["co_occurrence"][0] == {"a": "sizing_issue", "b": "delivery", "both_yes": 1, "share": 0.25,
                                     "lift": 1.0}
    m = filter_rows(df, "sizing_issue == 'yes' and rating >= 4")
    assert m["id"].tolist() == ["1", "2"]
    assert filter_rows(df, "attr_topic == 'other' and not needs_review == False")["id"].tolist() == ["3", "4"]


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    for f in ("reviews.csv", "reviews-v1.yaml", "teacher_labels.jsonl"):
        shutil.copy(EXAMPLES / "reviews" / f, tmp_path / f)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LATTICE_BACKEND", "fake")
    monkeypatch.setenv("COLUMNS", "160")
    return tmp_path


def ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def test_cli_full_journey(workdir):
    data = ["reviews.csv", "--text-col", "review", "--id-col", "review_id"]
    prof = json.loads(ok(["profile", *data, "--json"]))
    assert prof["rows"] == 400
    out = ok(["frame", "--use-case", "reviews", "--data", "reviews.csv", "--text-col", "review",
              "--describe", "Find reviews about sizing", "--out", "mine.yaml"])
    assert "wrote mine.yaml" in out
    prompt = (workdir / "frame_prompt.md").read_text()
    assert "Find reviews about sizing" in prompt and "Observable, not inferential" in prompt
    v = json.loads(ok(["validate", "mine.yaml", "--json"]))
    assert v["ok"] is True
    ok(["preview", *data[:1], "reviews-v1.yaml", *data[1:], "-n", "3"])
    ok(["teacher-sample", "reviews.csv", "reviews-v1.yaml", *data[1:], "-n", "30", "--pre-tag"])
    assert len(pd.read_csv(workdir / "teacher_sample.csv")) == 30
    assert "Allowed values" in (workdir / "label_prompt.md").read_text()
    cal = json.loads(ok(["calibrate", "reviews.csv", "reviews-v1.yaml", *data[1:], "--labels",
                         "teacher_labels.jsonl", "--json"]))
    assert len(cal["report"]) == 8
    failing = [r["attribute"] for r in cal["report"] if r["status"] == "failing"]
    run_args = ["run", "reviews.csv", "reviews-v1.yaml", *data[1:], "--calibration", "calibration.json",
                "--no-progress"]
    if failing:
        r = runner.invoke(app, run_args)
        assert r.exit_code == 2
        run_args.append("--force")
    ok(run_args)
    assert (workdir / "reviews_tagged.csv").exists() and (workdir / "reviews_tagged.run_manifest.json").exists()
    s = json.loads(ok(["summary", "reviews_tagged.csv", "--json"]))
    assert s["rows"] == 400
    f = json.loads(ok(["filter", "reviews_tagged.csv", "mentions_delivery == 'yes'", "--json", "--out", "d.csv"]))
    assert f["count"] == len(pd.read_csv(workdir / "d.csv")) > 0
    ok(["summary", "reviews_tagged.csv"])
    ok(["filter", "reviews_tagged.csv", "mentions_delivery == 'yes' and rating >= 4"])


def test_cli_errors(workdir):
    bad = workdir / "bad.yaml"
    bad.write_text("spec: x\nattributes:\n  - id: a1\n    type: yes_no\n    question: The text says x.\n"
                   "    examples: [{text: t, answer: maybe}]\n")
    assert runner.invoke(app, ["validate", str(bad)]).exit_code == 1
    r = runner.invoke(app, ["preview", "reviews.csv", "reviews-v1.yaml", "--text-col", "nope"])
    assert r.exit_code == 2 and "not found" in r.output
    r = runner.invoke(app, ["filter", "reviews.csv", "x.__class__"])
    assert r.exit_code == 2
    ok(["frame", "--out", "s.yaml"])
    assert runner.invoke(app, ["frame", "--out", "s.yaml"]).exit_code == 2  # no overwrite


def test_finetune_export(tmp_path):
    from lattice import Dataset, Spec

    spec = Spec.load(EXAMPLES / "feedback" / "feedback-v1.yaml")
    ds = Dataset.load(EXAMPLES / "feedback" / "feedback.csv", text_col="feedback", id_col="ticket_id")
    res = export_finetune(spec, ds, EXAMPLES / "feedback" / "teacher_labels.jsonl", tmp_path, holdout=0.25)
    assert res["train_rows"] == 90 and res["holdout_rows"] == 30
    rows = [json.loads(x) for x in (tmp_path / "finetune_train.jsonl").read_text().splitlines()]
    assert len(rows) == 90
    r0 = rows[0]
    assert r0["state"].startswith("Merchant tier:") and "\n\nText: " in r0["state"]
    assert r0["questions"]["is_bug"]["type"] == "choice" and r0["expected"]["is_bug"] in ("true", "false")
    assert isinstance(r0["expected"]["urgency"], int)  # scale -> level index
    hold_ids = {json.loads(x)["id"] for x in (tmp_path / "holdout_labels.jsonl").read_text().splitlines()}
    assert len(hold_ids) == 30
    ft = spec_with_checkpoint(spec, "/ckpt")
    assert ft.spec == "feedback-v1-ft" and ft.backend.checkpoint == "/ckpt" and ft.hash() != spec.hash()


def test_cli_keeps_attribute_ids_in_lint_output(workdir):
    s = workdir / "s.yaml"
    s.write_text("spec: x\nattributes:\n  - id: wider_impact\n    type: yes_no\n"
                 "    question: The problem would affect a wider set of customers.\n")
    out = ok(["validate", "s.yaml"])
    assert "[wider_impact]" in out
