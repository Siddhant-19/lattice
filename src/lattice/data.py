"""Loading, cleaning and profiling input data, and the long-text policy."""

from __future__ import annotations

import hashlib
import html
import math
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

FORMATS = {".csv": "csv", ".tsv": "tsv", ".xlsx": "xlsx", ".xls": "xlsx", ".jsonl": "jsonl",
           ".ndjson": "jsonl", ".txt": "txt", ".parquet": "parquet"}
TEXT_COL_GUESSES = ("text", "feedback", "review", "review_text", "comment", "comments", "body",
                    "message", "content", "description", "ticket")

# Token windows of Laya's encoder checkpoints (state + questions share it).
CONTEXT_LIMITS = {"en": 512, "multilingual": 1024, "long_context": 8192}


class DataError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# Cleaning and token estimates
# ---------------------------------------------------------------------------------------------
_TAG = re.compile(r"<[^>]{1,200}>")
_WS = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Strip HTML tags/entities and collapse whitespace. Missing values become ''."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value)
    if "<" in text:
        text = _TAG.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    return _WS.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    """Rough subword-token estimate without loading a tokenizer.

    ASCII text averages ~4 characters per token for English BPE vocabularies; other scripts are
    closer to 1.5. Good enough for profiling and lint budgets; never used for model input.
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return math.ceil((len(text) - non_ascii) / 4 + non_ascii / 1.5)


_SENT = re.compile(r"(?<=[.!?।])\s+")


def chunk_text(text: str, max_tokens: int) -> list[str]:
    """Split text into sentence-aligned chunks of at most ~max_tokens (estimated)."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    chunks: list[str] = []
    cur = ""
    for sent in _SENT.split(text):
        cand = f"{cur} {sent}".strip() if cur else sent
        if estimate_tokens(cand) <= max_tokens:
            cur = cand
            continue
        if cur:
            chunks.append(cur)
        # A single sentence longer than the budget is split on words.
        while estimate_tokens(sent) > max_tokens:
            words = sent.split(" ")
            take, acc = [], ""
            for w in words:
                nxt = f"{acc} {w}".strip()
                if estimate_tokens(nxt) > max_tokens and acc:
                    break
                acc = nxt
                take.append(w)
            chunks.append(acc)
            sent = " ".join(words[len(take):])
        cur = sent
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------------------------
# Language detection (lightweight; Laya's Router does the real routing at run time)
# ---------------------------------------------------------------------------------------------
_HINGLISH = {
    "hai", "hain", "nahi", "nahin", "kya", "mera", "meri", "mere", "mujhe", "bhi", "aur", "raha",
    "rahi", "kar", "karo", "kiya", "ki", "ka", "ko", "se", "toh", "yaar", "bahut", "accha",
    "acha", "kyun", "kuch", "abhi", "hota", "hoti", "wala", "wali", "bhai", "ho", "gaya", "gayi",
    "diya", "liya", "sab", "koi", "lekin", "par", "tha", "thi", "hum", "aap", "apna", "kab",
}
_EN_STOP = {
    "the", "and", "is", "it", "to", "of", "a", "in", "for", "this", "that", "was", "my", "on",
    "with", "not", "but", "are", "have", "i", "you", "very", "be", "they", "we", "at", "so",
}
_WORD = re.compile(r"[a-zA-ZÀ-ɏ']+")


def detect_language(text: str) -> str:
    """One of: en, hinglish, non_latin, other_latin, unknown."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "unknown"
    non_latin = sum(1 for ch in letters if ord(ch) > 0x024F)
    if non_latin / len(letters) > 0.3:
        return "non_latin"
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return "unknown"
    hi = sum(1 for w in words if w in _HINGLISH)
    en = sum(1 for w in words if w in _EN_STOP)
    if hi >= 2 and hi >= en * 0.5:
        return "hinglish"
    if en >= 1 or len(words) <= 3:
        return "en"
    return "other_latin"


# ---------------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------------
def _humanize(col: str) -> str:
    s = col.replace("_", " ").replace("-", " ").strip()
    return s[:1].upper() + s[1:]


def build_state(text: str, context: dict[str, Any] | None = None) -> str:
    """The text Laya reads: labelled context fields first, then the text itself."""
    if not context:
        return text
    lines = []
    for k, v in context.items():
        v = clean_text(v)
        if v:
            lines.append(f"{_humanize(k)}: {v}")
    if not lines:
        return text
    return "\n".join(lines) + "\n\nText: " + text


@dataclass
class Dataset:
    """A table of texts with an id column, optional context columns and passthrough columns."""

    df: pd.DataFrame
    text_col: str
    id_col: str | None = None
    context_cols: list[str] = field(default_factory=list)
    path: Path | None = None
    fmt: str = "csv"
    sheet: str | int | None = None

    # ---- construction ---------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, text_col: str | None = None, id_col: str | None = None,
             context_cols: list[str] | tuple[str, ...] = (), sheet: str | int | None = None) -> Dataset:
        p = Path(path)
        if not p.exists():
            raise DataError(f"file not found: {p}")
        fmt = FORMATS.get(p.suffix.lower())
        if fmt is None:
            raise DataError(f"unsupported file type {p.suffix!r}; use one of {sorted(set(FORMATS))}")
        df = read_table(p, fmt, sheet=sheet)
        if fmt == "txt":
            text_col = text_col or "text"
        text_col = text_col or _guess_text_col(df)
        ds = cls(df=df, text_col=text_col, id_col=id_col, context_cols=list(context_cols), path=p,
                 fmt=fmt, sheet=sheet)
        ds._check()
        return ds

    @classmethod
    def from_texts(cls, texts: list[str], ids: list[str] | None = None) -> Dataset:
        df = pd.DataFrame({"text": list(texts)})
        id_col = None
        if ids is not None:
            df.insert(0, "id", [str(i) for i in ids])
            id_col = "id"
        return cls(df=df, text_col="text", id_col=id_col, fmt="csv")

    @classmethod
    def from_records(cls, records: list[dict[str, Any]], text_col: str = "text", id_col: str | None = None,
                     context_cols: list[str] | tuple[str, ...] = ()) -> Dataset:
        ds = cls(df=pd.DataFrame.from_records(records), text_col=text_col, id_col=id_col,
                 context_cols=list(context_cols), fmt="jsonl")
        ds._check()
        return ds

    def _check(self) -> None:
        cols = list(self.df.columns)
        if self.text_col not in cols:
            raise DataError(f"text column {self.text_col!r} not found{_did_you_mean(self.text_col, cols)}; "
                            f"columns are: {cols}. Set it with --text-col (or `lattice init --text-col`).")
        if self.id_col is not None:
            if self.id_col not in cols:
                raise DataError(f"id column {self.id_col!r} not found{_did_you_mean(self.id_col, cols)}; "
                                f"columns are: {cols}")
            ids = self.df[self.id_col].astype(str)
            dupes = ids[ids.duplicated()].unique().tolist()
            if dupes:
                raise DataError(f"id column {self.id_col!r} has duplicate values, e.g. {dupes[:5]}. "
                                "Pick a column with one unique value per row, or leave the id out to use "
                                "row numbers.")
        missing = [c for c in self.context_cols if c not in cols]
        if missing:
            hints = "".join(_did_you_mean(m, cols) for m in missing)
            raise DataError(f"context column(s) {missing} not found{hints}; columns are: {cols}")

    # ---- access ---------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.df)

    @property
    def ids(self) -> list[str]:
        if self.id_col is None:
            return [str(i) for i in range(len(self.df))]
        return self.df[self.id_col].astype(str).tolist()

    @property
    def texts(self) -> list[str]:
        return [clean_text(v) for v in self.df[self.text_col].tolist()]

    def contexts(self, fields: list[str] | None = None) -> list[dict[str, Any]]:
        cols = self.context_cols if fields is None else fields
        if not cols:
            return [{} for _ in range(len(self.df))]
        return self.df[cols].to_dict(orient="records")

    def states(self, context_fields: list[str] | None = None) -> list[str]:
        """Model input per row. `context_fields` overrides the dataset's context columns."""
        fields = self.context_cols if context_fields is None else context_fields
        fields = [f for f in fields if f in self.df.columns]
        return [build_state(t, c) for t, c in zip(self.texts, self.contexts(fields), strict=True)]

    def subset(self, positions: list[int]) -> Dataset:
        """Rows at `positions`, keeping their original ids (row-index ids become a `_row_id` column)."""
        if self.id_col is None:
            df, id_col = self._with_row_ids(), "_row_id"
        else:
            df, id_col = self.df, self.id_col
        return Dataset(df=df.iloc[positions].reset_index(drop=True), text_col=self.text_col, id_col=id_col,
                       context_cols=self.context_cols, path=None, fmt=self.fmt, sheet=self.sheet)

    def _with_row_ids(self) -> pd.DataFrame:
        df = self.df.copy()
        df.insert(0, "_row_id", [str(i) for i in range(len(df))])
        return df

    def sample(self, n: int, seed: int = 0) -> Dataset:
        n = min(n, len(self))
        positions = sorted(random.Random(seed).sample(range(len(self)), n))
        return self.subset(positions)

    def head(self, n: int) -> Dataset:
        return self.subset(list(range(min(n, len(self)))))

    def file_hash(self) -> str:
        """Content hash of the input (file bytes when loaded from disk)."""
        h = hashlib.sha256()
        if self.path is not None and self.path.exists():
            with open(self.path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
        else:
            h.update(pd.util.hash_pandas_object(self.df.astype(str), index=True).values.tobytes())
        return h.hexdigest()[:16]


def _guess_text_col(df: pd.DataFrame) -> str:
    lower = {str(c).lower(): c for c in df.columns}
    for g in TEXT_COL_GUESSES:
        if g in lower:
            return lower[g]
    raise DataError("could not tell which column holds the text; pass --text-col (or `lattice init "
                    f"--text-col`). Columns are: {list(df.columns)}")


def _did_you_mean(name: str, cols: list) -> str:
    from lattice.project import suggest

    m = suggest(str(name), [str(c) for c in cols])
    return f" (did you mean {m!r}?)" if m else ""


def read_table(p: Path, fmt: str, sheet: str | int | None = None) -> pd.DataFrame:
    if fmt == "csv":
        return pd.read_csv(p, dtype=str, keep_default_na=False)
    if fmt == "tsv":
        return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
    if fmt == "xlsx":
        return pd.read_excel(p, sheet_name=sheet if sheet is not None else 0, dtype=str, keep_default_na=False)
    if fmt == "jsonl":
        return pd.read_json(p, lines=True, dtype=False)
    if fmt == "parquet":
        return pd.read_parquet(p)
    if fmt == "txt":
        lines = [ln.rstrip("\n") for ln in p.read_text(encoding="utf-8").splitlines()]
        return pd.DataFrame({"text": [ln for ln in lines if ln.strip()]})
    raise DataError(f"unsupported format {fmt}")  # pragma: no cover


# ---------------------------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------------------------
@dataclass
class Profile:
    rows: int
    empty_texts: int
    duplicate_texts: int
    tokens: dict[str, float]
    over_limit: dict[str, float]
    languages: dict[str, float]
    recommended_language: str
    recommended_long_text: str
    sample: list[dict[str, Any]]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _pct(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def profile(ds: Dataset, sample_n: int = 30, seed: int = 0) -> Profile:
    texts = ds.texts
    non_empty = [t for t in texts if t]
    toks = [estimate_tokens(t) for t in ds.states()]
    counts = Counter(texts)
    dupes = sum(c - 1 for t, c in counts.items() if t and c > 1)
    langs = Counter(detect_language(t) for t in non_empty) if non_empty else Counter()
    n = max(len(non_empty), 1)
    lang_share = {k: round(v / n, 3) for k, v in langs.most_common()}
    non_en = 1.0 - lang_share.get("en", 0.0) - lang_share.get("unknown", 0.0)
    rec_lang = "multilingual" if non_en > 0.10 else "en"
    limit = CONTEXT_LIMITS["multilingual" if rec_lang == "multilingual" else "en"]
    over = {
        f"over_{CONTEXT_LIMITS['en']}": round(sum(t > CONTEXT_LIMITS["en"] for t in toks) / max(len(toks), 1), 4),
        f"over_{CONTEXT_LIMITS['multilingual']}": round(
            sum(t > CONTEXT_LIMITS["multilingual"] for t in toks) / max(len(toks), 1), 4),
        f"over_{CONTEXT_LIMITS['long_context']}": round(
            sum(t > CONTEXT_LIMITS["long_context"] for t in toks) / max(len(toks), 1), 4),
    }
    over_share = sum(t > limit * 0.85 for t in toks) / max(len(toks), 1)  # questions need room too
    if over_share <= 0.02:
        rec_long = "truncate"
    elif max(toks, default=0) <= CONTEXT_LIMITS["long_context"]:
        rec_long = "long_context"
    else:
        rec_long = "chunk"
    notes = []
    if dupes:
        notes.append(f"{dupes} exact duplicate texts: each is processed once and answers are copied.")
    empty = len(texts) - len(non_empty)
    if empty:
        notes.append(f"{empty} empty texts: they are skipped and flagged for review.")
    if rec_lang == "multilingual":
        notes.append("Non-English text detected (Hindi/Hinglish or other): use language: multilingual or auto.")
    if rec_long != "truncate":
        notes.append(f"{over_share:.1%} of rows are near or over the {limit}-token window: "
                     f"suggested long_text: {rec_long}.")
    idx = sorted(random.Random(seed).sample(range(len(texts)), min(sample_n, len(texts))))
    ids = ds.ids
    sample = [{"id": ids[i], "text": texts[i], **{c: ds.df.iloc[i][c] for c in ds.context_cols}} for i in idx]
    return Profile(
        rows=len(texts),
        empty_texts=empty,
        duplicate_texts=dupes,
        tokens={
            "mean": round(statistics.fmean(toks), 1) if toks else 0.0,
            "p50": _pct(toks, 0.5), "p90": _pct(toks, 0.9), "p99": _pct(toks, 0.99),
            "max": float(max(toks, default=0)),
        },
        over_limit=over,
        languages=lang_share,
        recommended_language=rec_lang,
        recommended_long_text=rec_long,
        sample=sample,
        notes=notes,
    )
