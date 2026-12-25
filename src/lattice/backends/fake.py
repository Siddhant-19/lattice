"""A deterministic stand-in for Laya, for tests, CI and trying the CLI without a model download.

It answers yes/no by keyword overlap between the question (plus hint and options) and the text,
and choice/scale by hashing. The numbers mean nothing; the behaviour (shapes, determinism,
over-confidence that calibration has to fix) is what matters.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from lattice.backends.base import Prediction
from lattice.data import CONTEXT_LIMITS, estimate_tokens
from lattice.spec import Attribute, Spec

_STOP = set(
    ["a", "an", "the", "this", "that", "these", "those", "is", "are", "was", "were", "be", "been", "being", "of", "to", "in", "on", "for", "with", "about", "from", "by", "as", "at", "or", "and", "not", "no", "only", "any", "some", "all", "it", "its", "it's", "text", "feedback", "review", "reviews", "describes", "mentions", "says", "something", "what", "which", "who", "whom", "does", "do", "did", "has", "have", "had", "would", "could", "should", "can", "will", "than", "then", "there", "their", "they", "them", "product", "customer", "customers", "one", "more", "most", "other", "others", "such", "into", "out", "up", "down", "over", "under", "very"]
)
_TOKEN = re.compile(r"[a-z]{3,}")


def _hash01(*parts: str) -> float:
    h = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def keywords_for(attr: Attribute) -> set[str]:
    words = _TOKEN.findall(" ".join([attr.question, attr.hint or ""]).lower())
    return {_stem(w) for w in words if w not in _STOP}


class FakeBackend:
    name = "fake"

    def __init__(self, keywords: dict[str, list[str]] | None = None, fail_after_calls: int | None = None,
                 max_tokens: int = CONTEXT_LIMITS["en"]):
        self.keywords = {k: {_stem(w.lower()) for w in v} for k, v in (keywords or {}).items()}
        self.fail_after_calls = fail_after_calls
        self.max_tokens = max_tokens
        self.calls = 0
        self.states_seen = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def info(self) -> dict[str, Any]:
        return {"backend": "fake", "checkpoint": "fake", "revision": "0", "version": "0", "device": "cpu"}

    def predict(self, states: Sequence[str], spec: Spec) -> list[Prediction]:
        if self.fail_after_calls is not None and self.calls >= self.fail_after_calls:
            raise RuntimeError("FakeBackend: simulated crash")
        self.calls += 1
        self.states_seen += len(states)
        out = []
        for state in states:
            text = state.lower()
            words = {_stem(w) for w in _TOKEN.findall(text)}
            answers: dict[str, dict[str, float]] = {}
            for a in spec.attributes:
                answers[a.id] = self._answer(a, text, words)
            out.append(Prediction(answers=answers, truncated=estimate_tokens(state) > self.max_tokens,
                                  model="fake"))
        return out

    def _answer(self, a: Attribute, text: str, words: set[str]) -> dict[str, float]:
        noise = _hash01(a.id, text)
        if a.type == "yes_no":
            kws = self.keywords.get(a.id) or keywords_for(a)
            hits = len(kws & words)
            # Over-confident on purpose, like an uncalibrated model.
            p_yes = 0.55 + 0.4 * min(hits, 2) / 2 + 0.04 * noise if hits else 0.03 + 0.3 * noise
            p_yes = min(max(p_yes, 0.001), 0.999)
            return {"yes": round(p_yes, 4), "no": round(1 - p_yes, 4)}
        values = a.values
        weights = [0.2 + _hash01(a.id, v, text) ** 3 for v in values]
        if a.type == "choice":
            for i, (key, desc) in enumerate((a.options or {}).items()):
                kws = {_stem(w) for w in _TOKEN.findall(f"{key.replace('_', ' ')} {desc}".lower())} - _STOP
                weights[i] += 2.0 * len(kws & words)
        total = sum(weights)
        return {v: round(w / total, 4) for v, w in zip(values, weights, strict=True)}
