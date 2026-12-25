import math

import pytest

from lattice.backends.base import Prediction, make_backend
from lattice.backends.laya import LayaBackend, compile_spec, parse_answer
from lattice.calibrate import AttrCalibration, Calibration
from lattice.postprocess import PostProcessor, aggregate_chunks, apply_temperature, output_columns


# ---- Laya compile -------------------------------------------------------------------------------
def test_compile_never_uses_noul(spec):
    q = compile_spec(spec)
    assert q["is_bug"]["type"] == "choice"
    assert q["is_bug"]["criteria"] == {"true": spec.attribute("is_bug").question,
                                       "false": "The text does not say this."}
    assert "(all customers" in q["mentions_many"]["instructions"]
    assert q["request_type"] == {"type": "choice", "instructions": "What is the feedback mainly asking for?",
                                 "criteria": {"bug_fix": "Fix something broken", "new_feature": "Add something new",
                                              "other": "None of the above"}}
    assert q["urgency"] == {"type": "score", "instructions": "How urgent is this?",
                            "criteria": ["low", "medium", "high"]}
    assert all(v["type"] != "noul" for v in q.values())


def test_parse_answer(spec):
    a = spec.attribute("urgency")
    out = parse_answer(a, {"type": "score", "score": 1.2, "probabilities": {"0": 0.2, "1": 0.5, "2": 0.3}})
    assert out == pytest.approx({"low": 0.2, "medium": 0.5, "high": 0.3})
    b = spec.attribute("is_bug")
    assert parse_answer(b, {"probabilities": {"true": 0.6, "false": 0.2}}) == pytest.approx({"yes": 0.75, "no": 0.25})
    assert parse_answer(b, {"probabilities": {}}) == {"yes": 0.5, "no": 0.5}


class FakeRouter:
    def __init__(self):
        self.calls = []

    def predict_batch(self, requests, batch_size=None, sort_by_length=False):
        self.calls.append((requests, batch_size, sort_by_length))
        out = []
        for r in requests:
            answers = {}
            for qid, q in r["questions"].items():
                if q["type"] == "choice":
                    keys = list(q["criteria"])
                    answers[qid] = {"choice": keys[0], "probabilities": {k: 1 / len(keys) for k in keys}}
                else:
                    n = len(q["criteria"])
                    answers[qid] = {"score": 0.0, "probabilities": {str(i): 1 / n for i in range(n)}}
            out.append({"answers": answers, "usage": {"truncated": len(r["state"]) > 20, "state_tokens": 5},
                        "routing": {"model": r.get("model", "english")}})
        return out


def test_laya_backend_predict_with_router(spec):
    b = LayaBackend(batch_size=4)
    b._router = FakeRouter()
    preds = b.predict(["short", "a much longer text than twenty"], spec)
    reqs, bs, sort = b._router.calls[0]
    assert bs == 4 and sort is True
    assert "model" not in reqs[0]  # language auto -> Laya routes
    assert preds[0].truncated is False and preds[1].truncated is True
    assert set(preds[0].answers) == set(spec.attribute_ids)
    assert preds[0].answers["urgency"] == pytest.approx({"low": 1 / 3, "medium": 1 / 3, "high": 1 / 3})


@pytest.mark.parametrize("language, long_text, checkpoint, expected", [
    ("en", "truncate", None, {"model": "english"}),
    ("multilingual", "truncate", None, {"model": "multilingual"}),
    ("auto", "truncate", None, {}),
    ("en", "long_context", None, {"model": "multilingual", "max_len": 8192}),
    ("en", "truncate", "./ft", {"model": "custom"}),
    ("en", "long_context", "./ft", {"model": "custom", "max_len": 8192}),
])
def test_route_kwargs(spec, language, long_text, checkpoint, expected):
    s = spec.model_copy(update={"language": language, "long_text": long_text})
    assert LayaBackend(checkpoint=checkpoint)._route_kwargs(s) == expected


def test_make_backend(spec):
    assert make_backend(spec, "fake").name == "fake"
    b = make_backend(spec)
    assert isinstance(b, LayaBackend) and b.batch_size == 16
    with pytest.raises(ValueError):
        make_backend(spec, "nope")


# ---- post-processing ----------------------------------------------------------------------------
def test_apply_temperature():
    p = {"yes": 0.9, "no": 0.1}
    assert apply_temperature(p, 1.0) == p
    soft = apply_temperature(p, 2.0)
    assert 0.5 < soft["yes"] < 0.9 and math.isclose(sum(soft.values()), 1.0)
    sharp = apply_temperature(p, 0.5)
    assert sharp["yes"] > 0.9


def _pred(**answers):
    return Prediction(answers=answers)


def _full(spec, **over):
    base = {"is_bug": {"yes": 0.95, "no": 0.05}, "mentions_many": {"yes": 0.9, "no": 0.1},
            "single_order": {"yes": 0.1, "no": 0.9},
            "request_type": {"bug_fix": 0.8, "new_feature": 0.1, "other": 0.1},
            "urgency": {"low": 0.1, "medium": 0.2, "high": 0.7}}
    base.update(over)
    return _pred(**base)


def test_finalize_confident(spec):
    r = PostProcessor(spec).finalize(_full(spec), "x")
    assert r.attributes["is_bug"].value == "yes"
    assert r.derived["systemic"] == "yes"
    assert r.needs_review is False and r.review_reasons == []
    row = r.to_row()
    assert list(row) == output_columns(spec)
    assert row["attr_is_bug_p"] == 0.95
    d = r.to_dict()
    assert d["systemic"] == {"value": "yes"} and d["needs_review"] is False


def test_finalize_unsure_propagates(spec):
    r = PostProcessor(spec).finalize(_full(spec, mentions_many={"yes": 0.6, "no": 0.4},
                                          urgency={"low": 0.3, "medium": 0.3, "high": 0.4}))
    assert r.attributes["mentions_many"].value == "unsure"
    assert r.derived["systemic"] == "unsure"
    assert r.attributes["urgency"].value == "high"  # scale keeps its value but is flagged
    assert set(r.review_reasons) == {"mentions_many:low_confidence", "urgency:low_confidence"}
    assert r.needs_review


def test_finalize_with_calibration(spec):
    cal = Calibration(spec="test-v1", spec_hash=spec.hash(), attributes={
        "is_bug": AttrCalibration(temperature=3.0, threshold=0.8, status="weak"),
        "single_order": AttrCalibration(temperature=1.0, threshold=0.5, status="failing"),
    })
    r = PostProcessor(spec, cal).finalize(_full(spec))
    assert r.attributes["is_bug"].p < 0.95
    assert r.attributes["is_bug"].value == "unsure"  # softened below the 0.8 bar
    assert "single_order:failing_question" in r.review_reasons


def test_finalize_empty_and_truncated(spec):
    pp = PostProcessor(spec)
    e = pp.finalize(None, "e")
    assert e.review_reasons == ["empty_text"] and e.attributes["is_bug"].value == "unsure"
    assert e.derived["systemic"] == "unsure"
    p = _full(spec)
    p.truncated = True
    assert "text_truncated" in pp.finalize(p).review_reasons


def test_aggregate_chunks(spec):
    a = _full(spec, is_bug={"yes": 0.2, "no": 0.8}, urgency={"low": 1.0, "medium": 0.0, "high": 0.0})
    b = _full(spec, is_bug={"yes": 0.9, "no": 0.1}, urgency={"low": 0.0, "medium": 0.0, "high": 1.0})
    agg = aggregate_chunks([a, b], spec)
    assert agg.answers["is_bug"] == pytest.approx({"yes": 0.9, "no": 0.1})
    assert agg.answers["urgency"] == pytest.approx({"low": 0.5, "medium": 0.0, "high": 0.5})
    assert agg.meta["chunks"] == 2
