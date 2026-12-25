"""The project workflow: init -> status -> label -> check -> run -> results -> improve, with no flags."""

import json
import shutil
import sys
import types

import pandas as pd
import pytest
from typer.testing import CliRunner

from lattice.cli import app
from lattice.project import Project, guess_columns, suggest

from .conftest import EXAMPLES

runner = CliRunner()


def ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def _copy_labels(src, dst_csv, dst_jsonl):
    ids = set(pd.read_csv(dst_csv, dtype=str)["id"])
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    dst_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows if r["id"] in ids))


@pytest.fixture
def proj_dir(tmp_path, monkeypatch):
    shutil.copy(EXAMPLES / "reviews" / "reviews.csv", tmp_path / "reviews.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LATTICE_BACKEND", "fake")
    monkeypatch.setenv("COLUMNS", "160")
    monkeypatch.delenv("LATTICE_PROJECT", raising=False)
    return tmp_path


def test_guess_columns():
    df = pd.DataFrame({"ticket_id": ["a", "b"], "Body": ["it broke today", "please add x"], "stars": ["1", "5"]})
    g = guess_columns(df)
    assert g["text_col"] == "Body" and g["text_sure"] and g["id_col"] == "ticket_id" and g["others"] == ["stars"]
    df = pd.DataFrame({"n": ["1", "2"], "what they said": ["the app keeps crashing on launch", "great tool"],
                       "who": ["ann b", "bo c"]})
    g = guess_columns(df)
    assert g["text_col"] == "what they said" and g["id_col"] is None
    assert suggest("reveiw", ["review_id", "review", "rating"]) == "review"
    assert suggest("zzz", ["review"]) is None


def test_project_journey(proj_dir):
    r = runner.invoke(app, ["status"])
    assert r.exit_code == 2 and "lattice init" in r.output
    out = ok(["init", "reviews.csv", "--template", "reviews"])
    assert "text column review" in out and "id column review_id" in out and "lattice init -c rating" in out
    proj = Project.find()
    assert proj.text_col == "review" and proj.id_col == "review_id" and proj.spec_path.is_file()
    assert (proj_dir / "frame_prompt.md").is_file()
    assert json.loads(ok(["status", "--json"]))["next"] == "lattice label"

    out = ok(["label"])
    assert "graded_sample.csv" in out and "graded_labels.jsonl" in out and "lattice check" in out
    sample = proj_dir / "labels" / "graded_sample.csv"
    assert len(pd.read_csv(sample)) == 120
    assert "waiting to be labelled" in ok(["label"])  # no redraw
    assert json.loads(ok(["status", "--json"]))["next"] == "lattice label"
    _copy_labels(EXAMPLES / "reviews" / "all_labels.jsonl", sample, proj_dir / "labels" / "graded_labels.jsonl")
    assert "is labelled: 120 rows" in ok(["label"])
    assert json.loads(ok(["status", "--json"]))["next"] == "lattice check"

    out = ok(["check", "-n", "2"])
    assert "preview" in out and "trusted" in out and (proj_dir / "spec.calibration.json").is_file()
    # with failing questions, status points at the fix instead of a `lattice run` that would refuse
    n_failing = sum(a["status"] == "failing" for a in json.loads(
        (proj_dir / "spec.calibration.json").read_text())["attributes"].values())
    st = json.loads(ok(["status", "--json"]))
    assert st["next"] == ("lattice improve" if n_failing else "lattice run")
    if n_failing:
        assert "block the run" in ok(["status"]) and "improve" not in [s["name"] for s in st["steps"]]
    # commands run from a subfolder find the project
    sub = proj_dir / "sub"
    sub.mkdir()
    import os

    os.chdir(sub)
    ok(["run", "--force", "--no-progress"])
    os.chdir(proj_dir)
    assert (proj_dir / "results" / "reviews_tagged.csv").is_file()
    st = json.loads(ok(["status", "--json"]))
    assert st["next"] is None and [s["name"] for s in st["steps"]][:6] == [
        "data", "questions", "labels", "check", "run", "results"]
    assert "attributes" in ok(["results"])
    out = ok(["results", "--where", "sizing_issue == 'yes' and rating >= 4", "--out", "m.csv"])
    assert "rows match" in out and (proj_dir / "m.csv").is_file()
    # power commands take their defaults from the project too
    assert json.loads(ok(["profile", "--json"]))["rows"] == 400
    ok(["validate"])
    ok(["summary", "--json"])

    # editing the questions makes the calibration stale: run refuses with a clear message, status says check
    spec = proj.spec_path.read_text().replace("The review mentions", "The review talks about", 1)
    proj.spec_path.write_text(spec)
    r = runner.invoke(app, ["run", "--force", "--no-progress"])
    assert r.exit_code == 2 and "lattice check" in r.output
    assert json.loads(ok(["status", "--json"]))["next"] == "lattice check"


def test_init_updates_and_errors(proj_dir):
    r = runner.invoke(app, ["init"])
    assert r.exit_code == 2 and "give your data file" in r.output
    r = runner.invoke(app, ["init", "nope.csv"])
    assert r.exit_code == 2 and "not found" in r.output
    r = runner.invoke(app, ["init", "reviews.csv", "--text-col", "reveiw"])
    assert r.exit_code == 2 and "did you mean 'review'" in r.output
    assert not (proj_dir / "lattice.yaml").exists()  # nothing written on error
    ok(["init", "reviews.csv", "--template", "reviews"])
    out = ok(["init", "-c", "rating"])
    assert "updated lattice.yaml" in out and "context_fields" in out
    from lattice.spec import Spec

    assert Spec.load(proj_dir / "spec.yaml").context_fields == ["rating"]
    assert Project.find().context_cols == ["rating"]
    assert "already exists" in ok(["init", "--template", "feedback"])  # never overwrites the spec


def _fake_laya_train(monkeypatch):
    class TrainConfig:
        def __init__(self, **kw):
            self.kw = kw

    calls = {}

    def fake_finetune(data, model_dir, output_dir, config=None, device=None):
        import os

        os.makedirs(output_dir, exist_ok=True)
        calls.update(config=config.kw, device=device)
        return {"train_report": {"before": {"accuracy": 0.5}, "after": {"accuracy": 0.9}}}

    mod = types.ModuleType("laya.train")
    mod.TrainConfig, mod.finetune = TrainConfig, fake_finetune
    mod.resolve_checkpoint_dir = lambda repo: f"/cache/{repo}"
    monkeypatch.setitem(sys.modules, "laya", types.ModuleType("laya"))
    monkeypatch.setitem(sys.modules, "laya.train", mod)
    return calls


def test_improve_flow(proj_dir, monkeypatch):
    ok(["init", "reviews.csv", "--template", "reviews"])
    r = runner.invoke(app, ["improve"])
    assert r.exit_code == 2 and "lattice label" in r.output  # needs a test set first
    ok(["label"])
    labels = proj_dir / "labels"
    _copy_labels(EXAMPLES / "reviews" / "all_labels.jsonl", labels / "graded_sample.csv",
                 labels / "graded_labels.jsonl")
    out = ok(["improve"])
    assert "step 1 of 2" in out and "training_labels.jsonl" in out
    graded = set(pd.read_csv(labels / "graded_sample.csv", dtype=str)["id"])
    train = set(pd.read_csv(labels / "training_sample.csv", dtype=str)["id"])
    assert train and not graded & train
    _copy_labels(EXAMPLES / "reviews" / "all_labels.jsonl", labels / "training_sample.csv",
                 labels / "training_labels.jsonl")
    monkeypatch.setattr("lattice.workflow.detect_device", lambda device=None: "cpu")
    out = ok(["improve"])
    assert "No GPU found" in out and "colab.research.google.com" in out and "--cpu" in out
    assert not (proj_dir / "improve" / "model").exists()

    calls = _fake_laya_train(monkeypatch)
    out = ok(["improve", "--cpu", "--epochs", "1"])
    assert calls["device"] == "cpu" and calls["config"]["micro_batch"] == 2
    assert calls["config"]["gradient_checkpointing"] is True and calls["config"]["epochs"] == 1
    assert "before → after" in out
    ft = proj_dir / "spec-ft.yaml"
    assert ft.is_file() and "./improve/model" in ft.read_text()
    assert (proj_dir / "spec.calibration.json").is_file() and (proj_dir / "spec-ft.calibration.json").is_file()
    # the fake backend answers the same with either spec, so it is not better and the project keeps spec.yaml
    assert "not better" in out and Project.find().spec == "spec.yaml"


def test_is_better():
    from lattice.calibrate import AttrCalibration, Calibration
    from lattice.workflow import is_better

    def cal(statuses, bal):
        return Calibration(spec="s", spec_hash="h", n_labels=10, attributes={
            f"q{i}": AttrCalibration(threshold=0.5, status=s, metrics={"balanced_accuracy": b})
            for i, (s, b) in enumerate(zip(statuses, bal, strict=True))})

    before = cal(["trusted", "weak", "failing"], [0.9, 0.7, 0.5])
    assert is_better(before, cal(["trusted", "trusted", "failing"], [0.9, 0.8, 0.5]))
    assert is_better(before, cal(["trusted", "weak", "weak"], [0.9, 0.7, 0.6]))
    assert not is_better(before, cal(["trusted", "weak", "failing"], [0.9, 0.7, 0.5]))
    assert not is_better(before, cal(["weak", "weak", "weak"], [0.8, 0.8, 0.8]))
