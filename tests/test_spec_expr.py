import pytest

from lattice.expr import ExprError, compile_expr
from lattice.frame import USE_CASES, template_spec
from lattice.spec import Spec, SpecError


def test_roundtrip_and_hash(spec, tmp_path):
    p = tmp_path / "s.yaml"
    spec.save(p)
    again = Spec.load(p)
    assert again == spec
    assert again.hash() == spec.hash()
    changed = Spec.from_dict({**spec.model_dump(mode="json"), "review_threshold": 0.8})
    assert changed.hash() != spec.hash()


def test_values(spec):
    assert spec.attribute("is_bug").values == ["yes", "no"]
    assert spec.attribute("request_type").values == ["bug_fix", "new_feature", "other"]
    assert spec.attribute("urgency").values == ["low", "medium", "high"]
    assert spec.all_ids[-1] == "systemic"


@pytest.mark.parametrize("bad, msg", [
    ({"id": "x1", "type": "choice", "question": "Pick one please"}, "at least 2 options"),
    ({"id": "x1", "type": "scale", "question": "How much is it", "levels": ["a"]}, "at least 2 levels"),
    ({"id": "Bad-Id", "type": "yes_no", "question": "The text is fine."}, "pattern"),
    ({"id": "x1", "type": "yes_no", "question": "  "}, "empty"),
    ({"id": "x1", "type": "yes_no", "question": "The text is ok.", "options": {"a": "b", "c": "d"}}, "no options"),
])
def test_invalid_attributes(bad, msg):
    with pytest.raises(SpecError, match=msg):
        Spec.from_dict({"spec": "s", "attributes": [bad]})


def test_duplicate_ids_and_unknown_keys():
    a = {"id": "x", "type": "yes_no", "question": "The text says x."}
    with pytest.raises(SpecError, match="duplicate"):
        Spec.from_dict({"spec": "s", "attributes": [a, a]})
    with pytest.raises(SpecError, match="Extra inputs"):
        Spec.from_dict({"spec": "s", "attributes": [a], "bogus": 1})
    with pytest.raises(SpecError):
        Spec.load("does-not-exist.yaml")


def test_validate_raises_on_errors(spec):
    data = spec.model_dump(mode="json")
    data["derived"] = [{"id": "bad", "rule": "nope == 'yes'"}]
    s = Spec.from_dict(data)
    with pytest.raises(SpecError, match="unknown name"):
        s.validate()
    assert isinstance(spec.validate(), list)


@pytest.mark.parametrize("use_case", USE_CASES)
def test_templates_are_clean(use_case):
    s = template_spec(use_case)
    assert not [i for i in s.lint() if i.level in ("error", "warning")]


# ---- expressions ------------------------------------------------------------------------------
def test_expr_basics():
    row = {"a": "yes", "b": "no", "rating": "4", "n": None}
    assert compile_expr("a == 'yes' and b == 'no'")(row)
    assert compile_expr("rating >= 4")(row)  # numeric text compares as a number
    assert not compile_expr("rating > 4")(row)
    assert compile_expr("a in ['yes', 'unsure']")(row)
    assert compile_expr("not (b == 'yes')")(row)
    assert not compile_expr("n == 'x'")(row)  # missing never equals
    assert compile_expr("n != 'x'")(row)
    assert compile_expr("1 < 2 < 3")(row)


@pytest.mark.parametrize("src", ["__import__('os')", "a.upper()", "a[0]", "(lambda: 1)()", "a + b",
                                 "[x for x in a]", "f'{a}'"])
def test_expr_rejects_code(src):
    with pytest.raises(ExprError):
        compile_expr(src)


def test_expr_unknown_names():
    with pytest.raises(ExprError, match="unknown"):
        compile_expr("zzz == 1", allowed_names={"a"})
    with pytest.raises(ExprError, match="unknown name"):
        compile_expr("zzz == 1")({"a": 1})
    with pytest.raises(ExprError, match="parse"):
        compile_expr("a ==")


def test_relative_checkpoint_resolves_against_spec_folder(tmp_path):
    from lattice.backends.base import make_backend

    d = tmp_path / "bundle"
    d.mkdir()
    (d / "s.yaml").write_text("spec: x-ft\nbackend:\n  checkpoint: ./ckpt\nattributes:\n  - id: a\n    type: yes_no\n"
                              "    question: The text says a.\n")
    s = Spec.load(d / "s.yaml")
    assert s.backend.checkpoint == "./ckpt" and s.resolved_checkpoint() == str((d / "ckpt").resolve())
    moved = tmp_path / "elsewhere"
    (d).rename(moved)
    s2 = Spec.load(moved / "s.yaml")
    assert s2.hash() == s.hash() and s2 == s  # moving the folder keeps the hash, so the calibration
    assert s2.resolved_checkpoint() == str((moved / "ckpt").resolve())
    assert make_backend(s2).checkpoint == s2.resolved_checkpoint()
    hub = Spec.from_dict({"spec": "y", "backend": {"checkpoint": "me/laya-ft"},
                          "attributes": [{"id": "a", "type": "yes_no", "question": "The text says a."}]})
    assert hub.resolved_checkpoint() == "me/laya-ft"
