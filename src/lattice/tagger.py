"""Tagger: the one object for preview, calibration, batch runs and real-time tagging.

Create it once (it loads the model) and reuse it:

    tagger = Tagger.from_spec("feedback-v1.yaml", calibration="calibration.json")
    tagger.tag("Coupon not applying for any of my customers since yesterday")
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from lattice.backends.base import Backend, Prediction, make_backend
from lattice.data import CONTEXT_LIMITS, Dataset, build_state, chunk_text, clean_text
from lattice.postprocess import PostProcessor, TagResult, aggregate_chunks
from lattice.spec import Spec, SpecError

if TYPE_CHECKING:
    from lattice.calibrate import Calibration
    from lattice.runner import RunResult

# Tokens kept free for the questions when chunking (Laya's per-question head budget is ~192).
QUESTION_ROOM = 200


class CalibrationMismatch(SpecError):
    pass


class Tagger:
    def __init__(self, spec: Spec | str | Path, calibration: Calibration | str | Path | None = None,
                 backend: Backend | str | None = None, allow_mismatch: bool = False, **backend_kwargs: Any):
        self.spec = spec if isinstance(spec, Spec) else Spec.load(spec)
        self.calibration = _load_calibration(calibration)
        if self.calibration is not None and self.calibration.spec_hash != self.spec.hash() and not allow_mismatch:
            raise CalibrationMismatch(
                f"calibration was fitted for spec {self.calibration.spec!r} (hash {self.calibration.spec_hash}) "
                f"but this spec is {self.spec.spec!r} (hash {self.spec.hash()}). Recalibrate after editing a "
                "spec, or pass allow_mismatch=True / --allow-mismatch."
            )
        if backend is None or isinstance(backend, str):
            backend = make_backend(self.spec, backend, **backend_kwargs)
        self.backend: Backend = backend
        self.post = PostProcessor(self.spec, self.calibration)
        self._lock = threading.Lock()

    @classmethod
    def from_spec(cls, spec: str | Path | Spec, calibration: str | Path | Calibration | None = None,
                  backend: Backend | str | None = None, **kwargs: Any) -> Tagger:
        t = cls(spec, calibration=calibration, backend=backend, **kwargs)
        t.warmup()
        return t

    def warmup(self) -> None:
        """Load the model now rather than on the first call."""
        warm = getattr(self.backend, "warmup", None)
        if warm is not None:
            warm(self.spec.language)
        else:
            self.backend.load()

    def with_calibration(self, calibration: Calibration | str | Path | None) -> Tagger:
        """A Tagger sharing this one's loaded backend but with another calibration."""
        return Tagger(self.spec, calibration=calibration, backend=self.backend)

    # ---- raw predictions --------------------------------------------------------------------
    def predict_raw(self, texts: Sequence[str], contexts: Sequence[dict[str, Any]] | None = None
                    ) -> list[Prediction | None]:
        """Uncalibrated predictions, one per text; None for empty texts. Dedups identical states."""
        contexts = contexts if contexts is not None else [{}] * len(texts)
        fields = self.spec.context_fields
        units: list[list[str]] = []  # per text: the state(s) to send
        for text, ctx in zip(texts, contexts, strict=True):
            text = clean_text(text)
            if not text:
                units.append([])
                continue
            ctx = {k: ctx[k] for k in fields if k in ctx} if fields else dict(ctx)
            if self.spec.long_text == "chunk":
                lang = "multilingual" if self.spec.language == "multilingual" else "en"
                budget = CONTEXT_LIMITS[lang] - QUESTION_ROOM
                units.append([build_state(c, ctx) for c in chunk_text(text, budget)])
            else:
                units.append([build_state(text, ctx)])
        unique: dict[str, int] = {}
        for states in units:
            for s in states:
                unique.setdefault(s, len(unique))
        ordered = list(unique)
        preds: list[Prediction] = []
        if ordered:
            # Backends hold model state; serialise calls from several threads.
            with self._lock:
                preds = self.backend.predict(ordered, self.spec)
        out: list[Prediction | None] = []
        for states in units:
            if not states:
                out.append(None)
            else:
                out.append(aggregate_chunks([preds[unique[s]] for s in states], self.spec))
        return out

    # ---- tagging ----------------------------------------------------------------------------
    def tag_texts(self, texts: Sequence[str], contexts: Sequence[dict[str, Any]] | None = None,
                  ids: Sequence[str] | None = None) -> list[TagResult]:
        preds = self.predict_raw(texts, contexts)
        ids = ids if ids is not None else [None] * len(texts)
        return [self.post.finalize(p, i) for p, i in zip(preds, ids, strict=True)]

    def tag(self, text: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Tag one text in real time. Returns {attr: {value, p}, ..., needs_review, review_reasons}."""
        return self.tag_texts([text], [context or {}])[0].to_dict()

    def tag_many(self, texts: Sequence[str], contexts: Sequence[dict[str, Any]] | None = None
                 ) -> list[dict[str, Any]]:
        """Tag a small batch in one call (shares forward passes)."""
        return [r.to_dict() for r in self.tag_texts(texts, contexts)]

    def context_fields_for(self, ds: Dataset) -> list[str]:
        """The spec's context fields (or, if it names none, the dataset's) that exist in `ds`."""
        wanted = self.spec.context_fields or ds.context_cols
        return [f for f in wanted if f in ds.df.columns]

    def tag_dataset(self, ds: Dataset) -> list[TagResult]:
        return self.tag_texts(ds.texts, ds.contexts(self.context_fields_for(ds)), ds.ids)

    def preview(self, ds: Dataset | str | Path, n: int = 20, seed: int | None = None, **load_kwargs: Any
                ) -> pd.DataFrame:
        """Answers on the first `n` rows (or a random `n` with `seed`) as a DataFrame."""
        if not isinstance(ds, Dataset):
            ds = Dataset.load(ds, **load_kwargs)
        sub = ds.head(n) if seed is None else ds.sample(n, seed=seed)
        results = self.tag_dataset(sub)
        rows = [{"id": r.id, "text": t, **r.to_row()} for r, t in zip(results, sub.texts, strict=True)]
        return pd.DataFrame(rows)

    def tag_file(self, ds: Dataset | str | Path, out: str | Path, **kwargs: Any) -> RunResult:
        """Batch-tag a whole dataset into `out`, resumable. See lattice.runner.run."""
        from lattice.runner import run

        load_keys = ("text_col", "id_col", "context_cols", "sheet")
        load_kwargs = {k: kwargs.pop(k) for k in load_keys if k in kwargs}
        if not isinstance(ds, Dataset):
            ds = Dataset.load(ds, **load_kwargs)
        return run(self, ds, out, **kwargs)


def _load_calibration(c: Any) -> Calibration | None:
    if c is None:
        return None
    from lattice.calibrate import Calibration

    if isinstance(c, Calibration):
        return c
    return Calibration.load(c)
