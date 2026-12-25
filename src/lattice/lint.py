"""Lint rules for specs: the question-framing rules of the PRD (§8) plus structural checks.

Each issue has a level (error / warning / info) and a stable code, so tools and coding agents can
act on them. Errors block a run; warnings and infos are advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from lattice.data import estimate_tokens
from lattice.expr import ExprError, compile_expr
from lattice.spec import Attribute, Spec

# Laya's shared per-question option budget (question + options), in tokens.
OPTION_BUDGET = {"en": 192, "multilingual": 256}
MAX_OPTIONS = 8
MIN_ATTRS, MAX_ATTRS = 5, 15
ESCAPE_KEYS = {"other", "none", "not_mentioned", "unknown", "none_of_the_above", "n_a", "na", "neither",
               "not_applicable", "unclear", "no_request", "nothing"}

_INFERENTIAL = re.compile(
    r"\b(would|likely|probably|possibly|might|may be|wider|widespread|systemic|generally|overall|"
    r"in general|why|should|intends?|implies|imply|suggests?|indicates?|potential(ly)?|risk of)\b", re.I)
_QUESTION_START = re.compile(r"^(is|are|was|were|does|do|did|can|could|will|would|has|have|how|what|why|"
                             r"which|who|when|where|should)\b", re.I)
_OPAQUE_KEY = re.compile(r"^(q|opt|option|o|a|ans|choice|c|x)?_?\d+$|^[a-z]$")


@dataclass(frozen=True)
class LintIssue:
    level: str  # error | warning | info
    code: str
    message: str
    attr_id: str | None = None

    def __str__(self) -> str:
        where = f"[{self.attr_id}] " if self.attr_id else ""
        return f"{self.level.upper()} {self.code} {where}{self.message}"

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "code": self.code, "attr_id": self.attr_id, "message": self.message}


def _budget_text(a: Attribute) -> str:
    parts = [a.question, a.hint or ""]
    if a.type == "yes_no":
        parts += ["true", "false", a.question, "The text does not say this."]
    elif a.type == "choice":
        for k, v in (a.options or {}).items():
            parts += [k, v]
    else:
        parts += list(a.levels or [])
    return " ".join(parts)


def lint_attribute(a: Attribute, spec: Spec) -> list[LintIssue]:
    issues: list[LintIssue] = []
    q = a.question
    add = issues.append

    # Rule 1: one fact per question
    if re.search(r"\band/or\b", q, re.I):
        add(LintIssue("warning", "L101", "uses 'and/or': split into one question per fact.", a.id))
    elif a.type == "yes_no" and re.search(r"\band\b", q, re.I):
        add(LintIssue("info", "L101", "contains 'and': check it asks about one fact, not two.", a.id))

    # Rule 2: observable, not inferential
    m = _INFERENTIAL.search(q)
    if m:
        add(LintIssue("warning", "L102", f"inferential wording ('{m.group(0)}'): a small encoder answers what "
                      "the text shows, not what it implies. Decompose into observable signals and combine them "
                      "with a derived rule.", a.id))

    # Rule 3: statement to verify (yes_no)
    if a.type == "yes_no" and (q.rstrip().endswith("?") or _QUESTION_START.match(q)):
        add(LintIssue("info", "L103", "write yes/no questions as a statement to verify, e.g. 'The review "
                      "complains about the size or fit of the product.'", a.id))

    # Rule 4: self-explanatory option keys
    keys = list(a.options or {}) if a.type == "choice" else []
    opaque = [k for k in keys if _OPAQUE_KEY.match(k.lower())]
    if opaque:
        add(LintIssue("warning", "L104", f"option keys {opaque} are not self-explanatory; the model reads keys "
                      "more than descriptions, so use words like 'sizing_issue'.", a.id))

    # Rule 5: escape option
    if a.type == "choice" and not ESCAPE_KEYS.intersection(k.lower() for k in keys):
        add(LintIssue("warning", "L105", "no escape option: add 'other' or 'not_mentioned' so the model is "
                      "not forced into a wrong answer.", a.id))

    # Rule 6: few options
    n_opts = len(a.values)
    if n_opts > MAX_OPTIONS:
        add(LintIssue("warning", "L106", f"{n_opts} options: accuracy drops as options share a fixed budget; "
                      f"keep to {MAX_OPTIONS} or fewer, or use several yes/no questions.", a.id))

    # Rule 7: wording fits the option budget
    lang = "multilingual" if spec.language == "multilingual" else "en"
    budget = OPTION_BUDGET[lang]
    used = estimate_tokens(_budget_text(a)) + 2 * n_opts
    if used > budget:
        add(LintIssue("warning", "L107", f"question + options are ~{used} tokens, over the ~{budget}-token "
                      "option budget: shorten the wording or the option descriptions.", a.id))
    elif used > 0.8 * budget:
        add(LintIssue("info", "L107", f"question + options are ~{used} tokens, close to the ~{budget}-token "
                      "budget.", a.id))

    # Examples must use valid answers
    for ex in a.examples:
        if ex.answer not in a.values:
            add(LintIssue("error", "L201", f"example answer {ex.answer!r} is not one of {a.values}.", a.id))

    if a.depends_on is not None:
        if a.depends_on not in spec.attribute_ids:
            add(LintIssue("error", "L202", f"depends_on {a.depends_on!r} is not an attribute of this spec.", a.id))
        else:
            add(LintIssue("info", "L203", "depends_on is reserved for v2 and not enforced yet: the question "
                          "is asked on every row.", a.id))
    if len(q) < 12:
        add(LintIssue("warning", "L108", "question is very short; say what to look for in the text.", a.id))
    return issues


def lint_spec(spec: Spec, sample_texts: list[str] | None = None) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for a in spec.attributes:
        issues += lint_attribute(a, spec)

    # Rule 9: 5-15 attributes
    n = len(spec.attributes)
    if n > MAX_ATTRS:
        issues.append(LintIssue("warning", "L109", f"{n} attributes: more than {MAX_ATTRS} costs latency and "
                                "review effort; consider splitting the spec."))
    elif n < MIN_ATTRS:
        issues.append(LintIssue("info", "L109", f"{n} attributes: most useful specs have {MIN_ATTRS}-{MAX_ATTRS}."))

    # Derived rules parse and reference known ids (earlier derived ids allowed)
    known = set(spec.attribute_ids)
    for d in spec.derived:
        try:
            compile_expr(d.rule, allowed_names=known)
        except ExprError as e:
            issues.append(LintIssue("error", "L204", f"derived rule: {e}", d.id))
        known.add(d.id)

    if spec.review_threshold < 0.5:
        issues.append(LintIssue("warning", "L110", "review_threshold below 0.5 accepts answers the model is "
                                "less than even-odds sure of."))

    # Rule 8: grounded in the sample
    if sample_texts:
        from lattice.backends.fake import _TOKEN, _stem, keywords_for

        sample_words = [{_stem(w) for w in _TOKEN.findall(t.lower())} for t in sample_texts if t]
        for a in spec.attributes:
            if a.type != "yes_no":
                continue
            kws = keywords_for(a)
            support = sum(1 for words in sample_words if kws & words)
            if kws and support < 2:
                issues.append(LintIssue("info", "L111", f"only {support} of {len(sample_words)} sample rows share "
                                        "words with this question: the attribute is probably rare in this data "
                                        "(check before keeping it).", a.id))
    order = {"error": 0, "warning": 1, "info": 2}
    return sorted(issues, key=lambda i: (order[i.level], i.attr_id or "", i.code))


def estimate_runtime(spec: Spec, rows: int) -> dict[str, float]:
    """Rough wall-clock estimates in seconds.

    CPU: measured in the M0 spike on a 4-core cloud CPU, 1.0-2.0 s per text for 8 questions
    (docs/m0-spike.md). GPU: from Laya's published T4 figures, not yet measured by Lattice.
    """
    q = len(spec.attributes)
    cpu_per_row = (0.13 * q, 0.25 * q)
    gpu_per_row = (0.003 + 0.002 * q, 0.01 + 0.006 * q)  # batched T4
    return {
        "cpu_low_s": round(rows * cpu_per_row[0], 1), "cpu_high_s": round(rows * cpu_per_row[1], 1),
        "gpu_low_s": round(rows * gpu_per_row[0], 1), "gpu_high_s": round(rows * gpu_per_row[1], 1),
        "realtime_cpu_s": round(0.14 * q, 2),  # measured median tag(): 1.07 s for 8 questions
    }
