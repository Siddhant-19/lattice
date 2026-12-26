"""The attribute spec: a versioned YAML file that is the single source of truth for a run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

AttrType = Literal["yes_no", "choice", "scale"]
Language = Literal["auto", "en", "multilingual"]
LongTextPolicy = Literal["truncate", "long_context", "chunk"]

ID_PATTERN = r"^[a-z][a-z0-9_]{0,62}$"
YES, NO, UNSURE = "yes", "no", "unsure"


class SpecError(ValueError):
    """Raised when a spec cannot be loaded or has lint errors."""


class Example(BaseModel):
    """A labelled example. Used by the teacher prompt and fine-tuning; never sent to Laya."""

    model_config = ConfigDict(extra="forbid")
    text: str
    answer: str


class Attribute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=ID_PATTERN)
    type: AttrType = "yes_no"
    question: str
    hint: str | None = None
    options: dict[str, str] | None = None  # choice only: key -> description
    levels: list[str] | None = None  # scale only: ordered low -> high
    examples: list[Example] = Field(default_factory=list)
    depends_on: str | None = None  # reserved for v2; linted but not enforced

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _check_type_fields(self) -> Attribute:
        if self.type == "choice":
            if not self.options or len(self.options) < 2:
                raise ValueError(f"{self.id}: a choice attribute needs at least 2 options")
            if self.levels:
                raise ValueError(f"{self.id}: 'levels' is only for scale attributes")
        elif self.type == "scale":
            if not self.levels or len(self.levels) < 2:
                raise ValueError(f"{self.id}: a scale attribute needs at least 2 levels")
            if len(set(self.levels)) != len(self.levels):
                raise ValueError(f"{self.id}: scale levels must be unique")
            if self.options:
                raise ValueError(f"{self.id}: 'options' is only for choice attributes")
        else:  # yes_no
            if self.options or self.levels:
                raise ValueError(f"{self.id}: yes_no attributes take no options or levels")
        return self

    @property
    def values(self) -> list[str]:
        """The answer values this attribute can take, in model order (excluding 'unsure')."""
        if self.type == "yes_no":
            return [YES, NO]
        if self.type == "choice":
            return list(self.options or {})
        return list(self.levels or [])


class Derived(BaseModel):
    """An attribute computed by a rule over other attributes, e.g. likely_systemic."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=ID_PATTERN)
    rule: str
    description: str | None = None


class BackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "laya"
    # None = Laya's bundled checkpoints chosen by language. A Hub id or local dir = that checkpoint
    # (e.g. one you fine-tuned in Phase 4).
    checkpoint: str | None = None
    # None = Lattice's pinned reviewed revisions for the bundled checkpoints.
    revision: str | None = None
    device: str | None = None
    batch_size: int = Field(default=16, ge=1)


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    _source_dir: Path | None = PrivateAttr(default=None)

    spec: str = Field(description="Spec name and version, e.g. feedback-v1")
    description: str | None = None
    language: Language = "auto"
    review_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    context_fields: list[str] = Field(default_factory=list)
    long_text: LongTextPolicy = "truncate"
    backend: BackendConfig = Field(default_factory=BackendConfig)
    attributes: list[Attribute]
    derived: list[Derived] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Spec:
        seen: set[str] = set()
        for a in [*self.attributes, *self.derived]:
            if a.id in seen:
                raise ValueError(f"duplicate attribute id: {a.id}")
            seen.add(a.id)
        if not self.attributes:
            raise ValueError("a spec needs at least one attribute")
        return self

    # ---- io -------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> Spec:
        p = Path(path)
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise SpecError(f"spec file not found: {p}") from e
        except yaml.YAMLError as e:
            raise SpecError(f"{p}: invalid YAML: {e}") from e
        spec = cls.from_dict(data, source=str(p))
        spec._source_dir = p.resolve().parent
        return spec

    def __eq__(self, other: object) -> bool:  # content only; ignores where the spec was loaded from
        return isinstance(other, Spec) and self.model_dump() == other.model_dump()

    __hash__ = None  # type: ignore[assignment]

    def resolved_checkpoint(self) -> str | None:
        """backend.checkpoint, with a `./` or `../` path resolved against the spec file's folder.

        A relative checkpoint keeps a spec (and its hash, so its calibration) valid when the spec
        and checkpoint folder move together, e.g. from a Colab run to a laptop.
        """
        ck = self.backend.checkpoint
        if ck and ck.startswith(("./", "../", ".\\", "..\\")) and self._source_dir is not None:
            return str((self._source_dir / ck).resolve())
        return ck

    @classmethod
    def from_dict(cls, data: Any, source: str = "<dict>") -> Spec:
        if not isinstance(data, dict):
            raise SpecError(f"{source}: a spec must be a YAML mapping")
        try:
            return cls.model_validate(data)
        except Exception as e:  # pydantic.ValidationError -> friendlier type
            raise SpecError(f"{source}: {e}") from e

    @classmethod
    def from_yaml(cls, text: str) -> Spec:
        return cls.from_dict(yaml.safe_load(text), source="<yaml>")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_defaults=False, exclude_none=True)

    def to_yaml(self) -> str:
        data = self.to_dict()
        for a in data["attributes"]:
            if not a.get("examples"):
                a.pop("examples", None)
        if not data.get("derived"):
            data.pop("derived", None)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")

    # ---- identity ---------------------------------------------------------------------------
    def hash(self) -> str:
        """Stable content hash; calibration files and run checkpoints are tied to it."""
        canon = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]

    # ---- lookups ----------------------------------------------------------------------------
    def attribute(self, attr_id: str) -> Attribute:
        for a in self.attributes:
            if a.id == attr_id:
                return a
        raise KeyError(attr_id)

    @property
    def attribute_ids(self) -> list[str]:
        return [a.id for a in self.attributes]

    @property
    def all_ids(self) -> list[str]:
        return [*self.attribute_ids, *(d.id for d in self.derived)]

    # ---- linting ----------------------------------------------------------------------------
    def lint(self, sample_texts: list[str] | None = None):
        """All lint issues (errors and warnings) for this spec. See lattice.lint."""
        from lattice.lint import lint_spec

        return lint_spec(self, sample_texts=sample_texts)

    def validate(self, sample_texts: list[str] | None = None):  # type: ignore[override]
        """Raise SpecError on lint errors; return the list of warnings."""
        issues = self.lint(sample_texts=sample_texts)
        errors = [i for i in issues if i.level == "error"]
        if errors:
            raise SpecError("spec has errors:\n" + "\n".join(f"  - {i}" for i in errors))
        return [i for i in issues if i.level == "warning"]
