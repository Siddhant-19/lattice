import importlib.util
import sys

import pytest

from .conftest import ROOT

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def test_realtime_fastapi_example(monkeypatch):
    monkeypatch.setenv("LATTICE_BACKEND", "fake")
    monkeypatch.setenv("LATTICE_SPEC", str(ROOT / "examples" / "feedback" / "feedback-v1.yaml"))
    spec = importlib.util.spec_from_file_location("realtime_fastapi", ROOT / "examples" / "realtime_fastapi.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["realtime_fastapi"] = mod
    spec.loader.exec_module(mod)
    with TestClient(mod.app) as client:
        assert client.get("/health").json()["ok"] is True
        r = client.post("/tag", json={"text": "Checkout is broken for all my customers",
                                      "context": {"merchant_tier": "mid"}})
        assert r.status_code == 200
        body = r.json()
        assert body["is_bug"]["value"] in ("yes", "no", "unsure") and "likely_systemic" in body
        r = client.post("/tag-batch", json={"items": [{"text": "a"}, {"text": "b"}]})
        assert r.status_code == 200 and len(r.json()) == 2
        assert client.post("/tag", json={"text": ""}).status_code == 422
