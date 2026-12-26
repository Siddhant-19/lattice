"""Writing enriched files, and `summary` / `filter` over them."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from lattice.data import FORMATS, DataError, read_table
from lattice.expr import compile_expr
from lattice.spec import UNSURE, YES

OUT_FORMATS = ("csv", "tsv", "xlsx", "jsonl", "parquet")


def default_format(path: str | Path) -> str:
    fmt = FORMATS.get(Path(path).suffix.lower(), "csv")
    return "csv" if fmt == "txt" else fmt


def default_output_path(input_path: str | Path, fmt: str | None = None) -> Path:
    p = Path(input_path)
    fmt = fmt or default_format(p)
    ext = {"csv": ".csv", "tsv": ".tsv", "xlsx": ".xlsx", "jsonl": ".jsonl", "parquet": ".parquet"}[fmt]
    return p.with_name(f"{p.stem}_tagged{ext}")


def write_table(df: pd.DataFrame, path: str | Path, fmt: str | None = None) -> None:
    path = Path(path)
    fmt = fmt or default_format(path)
    if fmt not in OUT_FORMATS:
        raise DataError(f"cannot write format {fmt!r}; use one of {OUT_FORMATS}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if fmt == "csv":
        df.to_csv(tmp, index=False)
    elif fmt == "tsv":
        df.to_csv(tmp, index=False, sep="\t")
    elif fmt == "xlsx":
        df.to_excel(tmp, index=False, engine="openpyxl")
    elif fmt == "jsonl":
        df.to_json(tmp, orient="records", lines=True, force_ascii=False)
    else:
        df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_output(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise DataError(f"file not found: {p}")
    fmt = FORMATS.get(p.suffix.lower())
    if fmt is None or fmt == "txt":
        raise DataError(f"cannot read {p.suffix!r} as a Lattice output")
    df = read_table(p, fmt)
    if "needs_review" in df.columns:
        df["needs_review"] = df["needs_review"].map(_to_bool)
    for c in df.columns:
        if c.startswith("attr_") and c.endswith("_p"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def attribute_columns(df: pd.DataFrame) -> list[str]:
    """Answer columns (attr_<id>, not the _p probability columns), in file order."""
    # attr_x_p is a probability column only if attr_x exists too (an id may itself end in "_p")
    return [c for c in df.columns
            if c.startswith("attr_") and not (c.endswith("_p") and c[:-2] in df.columns)]


def summary(df: pd.DataFrame, top_pairs: int = 10) -> dict[str, Any]:
    """Per-attribute distribution, unsure rate, review share and top yes x yes co-occurrences."""
    if not attribute_columns(df):
        raise DataError("no attr_* columns found: is this a Lattice output file?")
    n = len(df)
    out: dict[str, Any] = {"rows": n, "attributes": {}, "co_occurrence": []}
    if "needs_review" in df.columns:
        nr = int(df["needs_review"].map(_to_bool).sum())
        out["needs_review"] = {"count": nr, "share": round(nr / n, 4) if n else 0.0}
    yes_no_cols = []
    for c in attribute_columns(df):
        vc = df[c].astype(str).value_counts()
        counts = {str(k): int(v) for k, v in vc.items()}
        info: dict[str, Any] = {
            "counts": counts,
            "shares": {k: round(v / n, 4) for k, v in counts.items()} if n else {},
            "unsure_rate": round(counts.get(UNSURE, 0) / n, 4) if n else 0.0,
        }
        pcol = f"{c}_p"
        if pcol in df.columns:
            info["mean_p"] = round(float(pd.to_numeric(df[pcol], errors="coerce").mean()), 4)
        out["attributes"][c[len("attr_"):]] = info
        if set(counts) <= {YES, "no", UNSURE}:
            yes_no_cols.append(c)
    pairs = []
    for a, b in combinations(yes_no_cols, 2):
        ya, yb = df[a].astype(str) == YES, df[b].astype(str) == YES
        both = int((ya & yb).sum())
        if not both:
            continue
        expected = ya.mean() * yb.mean() * n
        pairs.append({"a": a[5:], "b": b[5:], "both_yes": both, "share": round(both / n, 4),
                      "lift": round(both / expected, 2) if expected else None})
    pairs.sort(key=lambda d: (-d["both_yes"], d["a"], d["b"]))
    out["co_occurrence"] = pairs[:top_pairs]
    return out


def filter_rows(df: pd.DataFrame, expression: str) -> pd.DataFrame:
    """Rows matching a boolean expression over attributes (bare ids or attr_ names) and columns."""
    attr_cols = attribute_columns(df)
    names = set(df.columns) | {c[len("attr_"):] for c in attr_cols}
    expr = compile_expr(expression, allowed_names=names)
    records = df.to_dict(orient="records")
    mask = []
    for r in records:
        env = dict(r)
        for c in attr_cols:  # bare attribute ids win over passthrough columns of the same name
            env[c[len("attr_"):]] = r[c]
        mask.append(expr(env))
    return df[pd.Series(mask, index=df.index, dtype=bool)]
