"""In-process Laya backend: load once, compile the spec once, one forward pass per text.

Laya is imported lazily so the rest of Lattice (and its tests) works without torch installed.
Install it with `pip install "lattice-tags[laya]"` (pins laya==0.6.0).

Mapping from the Lattice spec to Laya's question format:

* yes_no -> a two-option `choice`: key `true` described by the question's own statement, key
  `false` described as "The text does not say this.", with the question as the instruction.
  Never Laya's `noul`: its model card reports `noul` can follow its internal true/false labels and
  answer a confident "no" on clearly positive text (laya issue #156). This encoding was chosen in
  the M0 spike (docs/m0-spike.md): of seven encodings tried on labelled rows it had the best
  macro-F1 together with one other, and the better accuracy of the two. Answers are mapped back to
  `yes` / `no`.
* choice -> `choice` with `criteria` = the options (key -> description).
* scale  -> `score` with `criteria` = the levels, low to high.

Routing is pinned to the encoder checkpoints (`english` / `multilingual`); Laya's vega lane is
switched off so answers are deterministic and CPU-fast. Revisions default to the reviewed commit
SHAs laya itself publishes, so the same spec gives the same answers until you change the pin.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from typing import Any

from lattice.backends.base import Prediction
from lattice.data import CONTEXT_LIMITS
from lattice.spec import Attribute, Spec

# yes_no encoding (see the module docstring). The `true` option is described by the statement itself.
TRUE_KEY, FALSE_KEY = "true", "false"
NO_DESC = "The text does not say this."

LAYA_VERSION = "0.6.0"


def compile_attribute(a: Attribute) -> dict[str, Any]:
    instructions = a.question if not a.hint else f"{a.question} ({a.hint})"
    if a.type == "yes_no":
        return {"type": "choice", "instructions": instructions,
                "criteria": {TRUE_KEY: a.question, FALSE_KEY: NO_DESC}}
    if a.type == "choice":
        return {"type": "choice", "instructions": instructions, "criteria": dict(a.options or {})}
    return {"type": "score", "instructions": instructions, "criteria": list(a.levels or [])}


def compile_spec(spec: Spec) -> dict[str, dict[str, Any]]:
    """Laya `questions` dict for a spec (cached by the backend per spec hash)."""
    return {a.id: compile_attribute(a) for a in spec.attributes}


def parse_answer(a: Attribute, ans: dict[str, Any]) -> dict[str, float]:
    """Laya answer -> probabilities over Attribute.values."""
    probs = ans.get("probabilities") or {}
    if a.type == "scale":
        levels = a.values
        out = {lvl: float(probs.get(str(i), 0.0)) for i, lvl in enumerate(levels)}
    elif a.type == "yes_no":
        out = {"yes": float(probs.get(TRUE_KEY, 0.0)), "no": float(probs.get(FALSE_KEY, 0.0))}
    else:
        out = {v: float(probs.get(v, 0.0)) for v in a.values}
    total = sum(out.values())
    if total <= 0:  # defensive: uniform rather than divide by zero
        return {k: 1.0 / len(out) for k in out}
    return {k: v / total for k, v in out.items()}


class LayaBackend:
    name = "laya"

    def __init__(self, checkpoint: str | None = None, revision: str | None = None, device: str | None = None,
                 batch_size: int = 16, max_loaded: int = 2, threads: int | None = None):
        self.checkpoint = checkpoint
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        self.max_loaded = max_loaded
        self.threads = threads
        self._router = None
        self._laya = None
        self._compiled: dict[str, dict[str, Any]] = {}

    # ---- lifecycle --------------------------------------------------------------------------
    def load(self) -> None:
        if self._router is not None:
            return
        try:
            import laya
            from laya import Router
            from laya.revisions import PINNED_REVISIONS
        except ImportError as e:  # pragma: no cover - exercised only without laya installed
            raise ImportError(
                "The Laya backend needs the 'laya' package: pip install \"lattice-tags[laya]\" "
                "(or use backend 'fake' to try the CLI without a model)."
            ) from e
        if self.threads:
            os.environ.setdefault("LAYA_THREADS", str(self.threads))
        try:
            import torch

            torch.manual_seed(0)
            if self.threads:
                torch.set_num_threads(self.threads)
        except ImportError:  # pragma: no cover
            pass
        self._laya = laya
        kwargs: dict[str, Any] = dict(device=self.device, max_loaded=self.max_loaded, vega=False,
                                      vega_default=False, standalone_repos=True)
        if self.revision:
            kwargs["revision"] = self.revision
        else:
            kwargs["revisions"] = {
                "english": PINNED_REVISIONS.get("convaiinnovations/laya"),
                "multilingual": PINNED_REVISIONS.get("convaiinnovations/laya-multilingual"),
            }
        self._router = Router(**kwargs)
        if self.checkpoint:
            self._router.register("custom", self.checkpoint, description="Lattice spec checkpoint")

    def warmup(self, language: str = "en") -> None:
        """Download (first time) and load the checkpoint(s) a spec will use."""
        self.load()
        names = ["custom"] if self.checkpoint else (["english", "multilingual"] if language == "auto"
                                                    else ["multilingual" if language == "multilingual"
                                                          else "english"])
        self._router.preload(names)

    def info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"backend": "laya", "checkpoint": self.checkpoint or "laya-encoders",
                                "revision": self.revision, "device": self.device or "auto"}
        try:
            import laya

            info["version"] = getattr(laya, "__version__", "unknown")
        except ImportError:
            info["version"] = None
        if self._router is not None:
            with contextlib.suppress(Exception):  # informational only
                info["loaded_revisions"] = self._router.loaded_revisions()
        return info

    # ---- inference --------------------------------------------------------------------------
    def _questions(self, spec: Spec) -> dict[str, dict[str, Any]]:
        key = spec.hash()
        if key not in self._compiled:
            self._compiled[key] = compile_spec(spec)
        return self._compiled[key]

    def _route_kwargs(self, spec: Spec) -> dict[str, Any]:
        kw: dict[str, Any]
        if self.checkpoint:
            kw = {"model": "custom"}
        elif spec.long_text == "long_context":
            # Only laya-multilingual reads up to 8,192 tokens; name it, or long English text would
            # route to the 512-token English checkpoint.
            kw = {"model": "multilingual"}
        elif spec.language == "en":
            kw = {"model": "english"}
        elif spec.language == "multilingual":
            kw = {"model": "multilingual"}
        else:
            kw = {}  # Laya's Router picks english / multilingual per text
        if spec.long_text == "long_context":
            kw["max_len"] = CONTEXT_LIMITS["long_context"]
        return kw

    def predict(self, states: Sequence[str], spec: Spec) -> list[Prediction]:
        self.load()
        questions = self._questions(spec)
        route = self._route_kwargs(spec)
        requests = [{"state": s, "questions": questions, **route} for s in states]
        results = self._router.predict_batch(requests, batch_size=self.batch_size, sort_by_length=True)
        out: list[Prediction] = []
        for r in results:
            answers = {a.id: parse_answer(a, r["answers"][a.id]) for a in spec.attributes}
            usage = r.get("usage") or {}
            routing = r.get("routing") or {}
            out.append(Prediction(answers=answers, truncated=bool(usage.get("truncated")),
                                  model=routing.get("model"),
                                  meta={"state_tokens": usage.get("state_tokens")}))
        return out
