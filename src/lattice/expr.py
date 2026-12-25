"""A small, safe boolean expression language for derived attributes and `lattice filter`.

Allowed: names, string/number/bool/None literals, lists/tuples of literals, comparisons
(== != < <= > >= in, not in), and/or/not, parentheses, unary minus. Nothing else: no calls,
attribute access, subscripts or arithmetic, so an expression from a spec or the command line can
never run code.

    sizing_issue == 'yes' and rating >= 4
    mentions_multiple_customers == 'yes' or describes_product_wide_behaviour == 'yes'
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any


class ExprError(ValueError):
    pass


_CMP = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class Expr:
    """A parsed, validated expression. Evaluate with `expr(row)` where row is a mapping."""

    def __init__(self, source: str):
        self.source = source
        self.tree = _parse(source)
        self.names = sorted({n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)})

    def __call__(self, row: Mapping[str, Any]) -> bool:
        return bool(_eval(self.tree.body, row))

    def __repr__(self) -> str:
        return f"Expr({self.source!r})"


@lru_cache(maxsize=256)
def _parse(source: str) -> ast.Expression:
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"cannot parse expression {source!r}: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Name | ast.Load | ast.Expression | ast.BoolOp | ast.And | ast.Or
                      | ast.UnaryOp | ast.Not | ast.USub | ast.Compare | ast.List | ast.Tuple):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, str | int | float | bool | type(None)):
                raise ExprError(f"unsupported literal in {source!r}")
            continue
        if isinstance(node, tuple(_CMP)):
            continue
        raise ExprError(f"unsupported syntax {type(node).__name__!r} in expression {source!r}")
    return tree


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _eval(node: ast.AST, row: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(_eval(v, row) for v in node.values)
        return any(_eval(v, row) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, row)
        if isinstance(node.op, ast.Not):
            return not val
        return -val
    if isinstance(node, ast.Compare):
        left = _eval(node.left, row)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval(comp, row)
            if _is_missing(left) or _is_missing(right):
                # Missing values never satisfy a comparison except '!=' / 'not in'.
                ok = isinstance(op, ast.NotEq | ast.NotIn) and not (_is_missing(left) and _is_missing(right))
            else:
                try:
                    ok = _CMP[type(op)](_coerce(left, right), right)
                except TypeError:
                    ok = False
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Name):
        if node.id not in row:
            raise ExprError(f"unknown name {node.id!r}; available: {', '.join(sorted(map(str, row)))}")
        return row[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List | ast.Tuple):
        return [_eval(e, row) for e in node.elts]
    raise ExprError(f"unsupported syntax {type(node).__name__}")  # pragma: no cover


def _coerce(left: Any, right: Any) -> Any:
    """Compare numbers read from text files as numbers ('4' >= 4)."""
    if isinstance(left, str) and isinstance(right, int | float) and not isinstance(right, bool):
        try:
            return float(left)
        except ValueError:
            return left
    return left


def compile_expr(source: str, allowed_names: set[str] | None = None) -> Expr:
    e = Expr(source)
    if allowed_names is not None:
        unknown = [n for n in e.names if n not in allowed_names and n not in ("True", "False", "None")]
        if unknown:
            raise ExprError(f"unknown name(s) {unknown} in {source!r}")
    return e
