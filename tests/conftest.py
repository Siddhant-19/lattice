from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lattice import Spec, Tagger
from lattice.backends.fake import FakeBackend

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

SMALL_SPEC = """
spec: test-v1
review_threshold: 0.7
context_fields: [rating]
attributes:
  - id: is_bug
    type: yes_no
    question: "The feedback reports something that is broken or not working."
  - id: mentions_many
    type: yes_no
    question: "The feedback says that many customers are affected."
    hint: "all customers, everyone, many users = yes"
  - id: single_order
    type: yes_no
    question: "The feedback is about one specific order."
  - id: request_type
    type: choice
    question: "What is the feedback mainly asking for?"
    options:
      bug_fix: "Fix something broken"
      new_feature: "Add something new"
      other: "None of the above"
  - id: urgency
    type: scale
    question: "How urgent is this?"
    levels: [low, medium, high]
derived:
  - id: systemic
    rule: "mentions_many == 'yes' and single_order == 'no'"
"""


@pytest.fixture
def spec() -> Spec:
    return Spec.from_yaml(SMALL_SPEC)


@pytest.fixture
def fake() -> FakeBackend:
    return FakeBackend(keywords={"is_bug": ["broken", "fails", "error"], "mentions_many": ["all", "everyone"],
                                 "single_order": ["order"]})


@pytest.fixture
def tagger(spec, fake) -> Tagger:
    return Tagger(spec, backend=fake)


@pytest.fixture
def texts() -> list[str]:
    return [
        "Checkout is broken for everyone since the update",
        "Please add dark mode",
        "My order 123 was charged twice, payment fails",
        "",
        "Checkout is broken for everyone since the update",
        "Love it",
    ]


@pytest.fixture
def csv_file(tmp_path, texts) -> Path:
    df = pd.DataFrame({"tid": [f"T{i}" for i in range(len(texts))], "rating": [1, 5, 2, 3, 1, 5],
                       "text": texts})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)
    return p
