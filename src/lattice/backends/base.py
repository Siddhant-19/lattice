"""The backend protocol. Laya is the default; anything with the same shape can plug in (e.g. Jev)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from lattice.spec import Spec


@dataclass
class Prediction:
    """Raw (uncalibrated) answers for one state.

    `answers[attr_id]` maps every value of that attribute (Attribute.values, in order) to a
    probability. Backends must return all attributes of the spec.
    """

    answers: dict[str, dict[str, float]]
    truncated: bool = False
    model: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Backend(Protocol):
    name: str

    def load(self) -> None:
        """Download/load weights. Called once; must be idempotent."""

    def predict(self, states: Sequence[str], spec: Spec) -> list[Prediction]:
        """Answer every attribute of `spec` for every state, in order."""

    def info(self) -> dict[str, Any]:
        """Versions, checkpoint and revision, device: recorded in manifests and calibration files."""


def make_backend(spec: Spec, name: str | None = None, **kwargs: Any) -> Backend:
    """Build the backend named by `name` (or by the spec), configured from the spec."""
    name = (name or spec.backend.name).lower()
    if name == "laya":
        from lattice.backends.laya import LayaBackend

        cfg = spec.backend
        return LayaBackend(checkpoint=kwargs.pop("checkpoint", spec.resolved_checkpoint()),
                           revision=kwargs.pop("revision", cfg.revision),
                           device=kwargs.pop("device", cfg.device),
                           batch_size=kwargs.pop("batch_size", cfg.batch_size), **kwargs)
    if name == "fake":
        from lattice.backends.fake import FakeBackend

        return FakeBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}; available: laya, fake")
