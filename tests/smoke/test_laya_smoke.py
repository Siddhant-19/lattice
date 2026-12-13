"""Smoke test with the real Laya model (downloads ~650 MB the first time).

Run with:  pip install -e ".[laya,dev]" && pytest -m laya tests/smoke -s
CI runs it on a schedule (.github/workflows/smoke.yml), not on every PR.
"""

from __future__ import annotations

import time

import pandas as pd
import pytest

from lattice import Dataset, Spec, Tagger
from lattice.runner import run

from ..conftest import EXAMPLES

pytestmark = pytest.mark.laya
laya = pytest.importorskip("laya")


@pytest.fixture(scope="module")
def tagger():
    spec = Spec.load(EXAMPLES / "reviews" / "reviews-v1.yaml").model_copy(update={"language": "en"})
    t = Tagger(spec, backend="laya", device="cpu")
    started = time.perf_counter()
    t.warmup()
    print(f"\nload: {time.perf_counter() - started:.1f}s  backend: {t.backend.info()}")
    return t


def test_realtime_tag(tagger):
    started = time.perf_counter()
    r = tagger.tag("Runs a full size small, had to return it.", context={"rating": 2, "product_name": "jeans"})
    print(f"tag(): {time.perf_counter() - started:.2f}s -> {r}")
    assert r["sizing_issue"]["value"] in ("yes", "no", "unsure")
    assert set(r) >= {"mentions_delivery", "main_topic", "needs_review"}


def test_batch_50_rows_deterministic(tagger, tmp_path):
    ds = Dataset.load(EXAMPLES / "reviews" / "reviews.csv", text_col="review", id_col="review_id").head(50)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    started = time.perf_counter()
    res = run(tagger, ds, a, progress=False, checkpoint_every=20)
    print(f"50 rows: {res.seconds:.1f}s ({res.seconds / 50:.2f}s/row); total {time.perf_counter() - started:.1f}s")
    run(tagger, ds, b, progress=False, checkpoint_every=50)
    da, db = pd.read_csv(a), pd.read_csv(b)
    answer_cols = [c for c in da.columns if c.startswith("attr_") and not c.endswith("_p")]
    assert (da[answer_cols] == db[answer_cols]).all().all()
    pd.testing.assert_frame_equal(da, db, atol=1e-3, check_exact=False)
