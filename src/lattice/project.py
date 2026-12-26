"""A Lattice project: `lattice.yaml` remembers the data file, its columns and the spec.

With a project, commands need no file names or column flags: `lattice init reviews.csv` once, then
`lattice status` says what to do next. Every file the workflow produces has a fixed place in the
project folder (see `Project`'s path properties), so commands find each other's output.
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

PROJECT_FILE = "lattice.yaml"

ID_COL_GUESSES = ("id", "row_id", "review_id", "ticket_id", "feedback_id", "comment_id", "message_id",
                  "response_id", "uuid", "key")


class ProjectError(ValueError):
    """No project where one is needed, or a project file that cannot be read."""


class Project(BaseModel):
    """The settings in `lattice.yaml`. Paths are relative to the folder holding it."""

    model_config = ConfigDict(extra="forbid")

    lattice_project: int = 1
    data: str
    text_col: str | None = None
    id_col: str | None = None
    context_cols: list[str] = Field(default_factory=list)
    sheet: str | None = None
    spec: str = "spec.yaml"
    backend: str | None = None
    device: str | None = None

    _root: Path = PrivateAttr(default_factory=Path.cwd)

    # ---- find / load / save -------------------------------------------------------------------
    @classmethod
    def find(cls, start: str | Path | None = None) -> Project | None:
        """The project in `start` (default: the current folder) or the nearest parent, else None.

        `LATTICE_PROJECT` (a folder or a lattice.yaml path) overrides the search.
        """
        env = os.environ.get("LATTICE_PROJECT")
        if env:
            p = Path(env)
            return cls.load(p if p.name == PROJECT_FILE else p / PROJECT_FILE)
        here = Path(start or Path.cwd()).resolve()
        for d in (here, *here.parents):
            if (d / PROJECT_FILE).is_file():
                return cls.load(d / PROJECT_FILE)
        return None

    @classmethod
    def load(cls, path: str | Path) -> Project:
        path = Path(path)
        if not path.is_file():
            raise ProjectError(f"project file not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            proj = cls.model_validate(raw)
        except Exception as e:  # yaml or validation error
            raise ProjectError(f"{path} is not a valid Lattice project file: {e}") from None
        proj._root = path.resolve().parent
        return proj

    def save(self) -> Path:
        data = self.model_dump(mode="json")
        keep = {k: v for k, v in data.items() if v not in (None, []) or k in ("data", "spec")}
        text = ("# Lattice project. Commands run in this folder use these settings.\n"
                "# Change them with `lattice init --text-col ...` (or edit this file).\n")
        text += yaml.safe_dump(keep, sort_keys=False, allow_unicode=True)
        self.path.write_text(text, encoding="utf-8")
        return self.path

    @classmethod
    def create(cls, root: str | Path, **fields: Any) -> Project:
        proj = cls.model_validate(fields)
        proj._root = Path(root).resolve()
        return proj

    # ---- places -------------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root

    @property
    def path(self) -> Path:
        return self._root / PROJECT_FILE

    def rel(self, p: str | Path) -> str:
        """`p` as shown to the user: relative to the current folder when that is shorter."""
        p = Path(p)
        try:
            r = os.path.relpath(p.resolve(), Path.cwd())
        except ValueError:  # another drive on Windows
            return str(p)
        return r if len(r) <= len(str(p)) else str(p)

    @property
    def data_path(self) -> Path:
        return self._root / self.data

    @property
    def spec_path(self) -> Path:
        return self._root / self.spec

    @property
    def base_spec_path(self) -> Path:
        """The spec before any `lattice improve` (spec-ft.yaml -> spec.yaml)."""
        p = self.spec_path
        return p.with_name(p.stem[:-3] + p.suffix) if p.stem.endswith("-ft") else p

    @property
    def improved_spec_path(self) -> Path:
        p = self.base_spec_path
        return p.with_name(p.stem + "-ft" + p.suffix)

    def calibration_path(self, spec_path: Path | None = None) -> Path:
        """Each spec has its own calibration file, so switching specs never mixes them up."""
        sp = spec_path or self.spec_path
        return sp.with_name(sp.stem + ".calibration.json")

    def disagreements_path(self, spec_path: Path | None = None) -> Path:
        sp = spec_path or self.spec_path
        return sp.with_name(sp.stem + ".disagreements.csv")

    @property
    def labels_dir(self) -> Path:
        return self._root / "labels"

    def sample_path(self, training: bool = False) -> Path:
        return self.labels_dir / ("training_sample.csv" if training else "graded_sample.csv")

    def prompt_path(self, training: bool = False) -> Path:
        return self.labels_dir / ("training_label_prompt.md" if training else "graded_label_prompt.md")

    def labels_jsonl_path(self, training: bool = False) -> Path:
        return self.labels_dir / ("training_labels.jsonl" if training else "graded_labels.jsonl")

    @property
    def results_dir(self) -> Path:
        return self._root / "results"

    def output_path(self, fmt: str | None = None) -> Path:
        from lattice.output import default_output_path

        return self.results_dir / default_output_path(self.data_path, fmt).name

    def latest_output(self) -> Path | None:
        if not self.results_dir.is_dir():
            return None
        stem = self.data_path.stem + "_tagged"
        found = [p for p in self.results_dir.iterdir() if p.is_file() and p.stem == stem]
        return max(found, key=lambda p: p.stat().st_mtime) if found else None

    @property
    def improve_dir(self) -> Path:
        return self._root / "improve"

    # ---- labels ---------------------------------------------------------------------------
    def labels_file(self, training: bool = False) -> Path | None:
        """The labels to use: the JSONL from an LLM if present, else the sample CSV if any cell is filled."""
        j = self.labels_jsonl_path(training)
        if j.is_file() and j.stat().st_size > 0:
            return j
        c = self.sample_path(training)
        if c.is_file() and _csv_has_labels(c):
            return c
        return None

    # ---- data ---------------------------------------------------------------------------------
    def dataset(self):
        from lattice.data import Dataset

        return Dataset.load(self.data_path, text_col=self.text_col, id_col=self.id_col,
                            context_cols=self.context_cols, sheet=self.sheet)


def _csv_has_labels(path: Path) -> bool:
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    skip = {"id", "text"}
    cols = [c for c in df.columns if c not in skip]
    return any(df[c].str.strip().ne("").any() for c in cols if c in df)


# ---------------------------------------------------------------------------------------------
# Column guessing for `lattice init`
# ---------------------------------------------------------------------------------------------
def guess_columns(df) -> dict[str, Any]:
    """Text and id columns for a raw table, with how sure we are and the other columns.

    Returns {text_col, text_reason, text_sure, id_col, others}.
    """
    from lattice.data import TEXT_COL_GUESSES

    cols = [str(c) for c in df.columns]
    lower = {c.lower(): c for c in cols}
    lengths = {c: df[c].astype(str).str.len().mean() for c in cols}
    text_col, reason, sure = None, "", False
    for g in TEXT_COL_GUESSES:
        if g in lower:
            text_col, reason, sure = lower[g], "its name", True
            break
    if text_col is None and cols:
        wordy = [c for c in cols if _mostly_words(df[c])]
        pool = wordy or cols
        ranked = sorted(pool, key=lambda c: -lengths[c])
        text_col = ranked[0]
        reason = "it has the longest text"
        runner_up = lengths[ranked[1]] if len(ranked) > 1 else 0
        sure = lengths[text_col] >= 2 * max(runner_up, 1)
    id_col = None
    for c in cols:
        lc = c.lower()
        if c == text_col:
            continue
        if lc in ID_COL_GUESSES or lc.endswith("_id") or lc.endswith(" id"):
            vals = df[c].astype(str)
            if vals.str.strip().ne("").all() and not vals.duplicated().any():
                id_col = c
                break
    others = [c for c in cols if c not in (text_col, id_col)]
    return {"text_col": text_col, "text_reason": reason, "text_sure": sure, "id_col": id_col, "others": others}


def _mostly_words(series) -> bool:
    s = series.astype(str).head(200)
    if not len(s):
        return False
    has_space = s.str.contains(r"[A-Za-z\u00C0-\uFFFF]+\s+\S", regex=True).mean()
    return has_space >= 0.5


def suggest(name: str, choices: list[str]) -> str | None:
    """The closest of `choices` to `name` (case-insensitive), if any is close."""
    low = {c.lower(): c for c in map(str, choices)}
    m = difflib.get_close_matches(name.lower(), list(low), n=1, cutoff=0.6)
    return low[m[0]] if m else None
