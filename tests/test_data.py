import json

import pandas as pd
import pytest

from lattice.data import (
    DataError,
    Dataset,
    build_state,
    chunk_text,
    clean_text,
    detect_language,
    estimate_tokens,
    profile,
)

from .conftest import EXAMPLES


def test_clean_text():
    assert clean_text("<p>Hello&nbsp;<b>world</b></p>\n\n ok") == "Hello world ok"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text(5) == "5"


def test_build_state():
    assert build_state("hi", {}) == "hi"
    assert build_state("hi", {"product_name": "Shoe", "rating": 4, "empty": ""}) == \
        "Product name: Shoe\nRating: 4\n\nText: hi"


def test_chunk_text_respects_budget():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, 50)
    assert len(chunks) > 5
    assert all(estimate_tokens(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    long_word_sentence = "word " * 500
    assert all(estimate_tokens(c) <= 50 for c in chunk_text(long_word_sentence.strip(), 50))
    assert chunk_text("short", 50) == ["short"]


@pytest.mark.parametrize("text, lang", [
    ("The delivery was late and the box was broken", "en"),
    ("Size bahut chhota hai, return karna pada yaar", "hinglish"),
    ("मुझसे मार्च में दो बार शुल्क लिया गया", "non_latin"),
    ("La aplicación se cierra cada vez que abro la configuración", "other_latin"),
    ("!!!", "unknown"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_load_formats(tmp_path):
    df = pd.DataFrame({"id": ["a", "b"], "review": ["good", "bad <b>x</b>"], "rating": [5, 1]})
    df.to_csv(tmp_path / "d.csv", index=False)
    df.to_csv(tmp_path / "d.tsv", index=False, sep="\t")
    df.to_excel(tmp_path / "d.xlsx", index=False)
    df.to_json(tmp_path / "d.jsonl", orient="records", lines=True)
    df.to_parquet(tmp_path / "d.parquet")
    for ext in ("csv", "tsv", "xlsx", "jsonl", "parquet"):
        ds = Dataset.load(tmp_path / f"d.{ext}", id_col="id", context_cols=["rating"])
        assert ds.text_col == "review"  # guessed
        assert ds.ids == ["a", "b"]
        assert ds.texts == ["good", "bad x"]
        assert ds.states()[0] == "Rating: 5\n\nText: good"
    (tmp_path / "d.txt").write_text("one\n\ntwo\n", encoding="utf-8")
    ds = Dataset.load(tmp_path / "d.txt")
    assert ds.texts == ["one", "two"] and ds.ids == ["0", "1"]


def test_load_errors(tmp_path):
    pd.DataFrame({"id": ["a", "a"], "body": ["x", "y"]}).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(DataError, match="duplicate"):
        Dataset.load(tmp_path / "d.csv", id_col="id")
    with pytest.raises(DataError, match="not found"):
        Dataset.load(tmp_path / "d.csv", text_col="nope")
    with pytest.raises(DataError, match="context"):
        Dataset.load(tmp_path / "d.csv", context_cols=["nope"])
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "e.csv", index=False)
    with pytest.raises(DataError, match="which column holds the text"):
        Dataset.load(tmp_path / "e.csv")
    (tmp_path / "f.doc").write_text("x")
    with pytest.raises(DataError, match="unsupported"):
        Dataset.load(tmp_path / "f.doc")
    with pytest.raises(DataError, match="not found"):
        Dataset.load(tmp_path / "missing.csv")


def test_subset_keeps_row_ids(csv_file):
    ds = Dataset.load(csv_file)
    sub = ds.subset([2, 4])
    assert sub.ids == ["2", "4"]
    assert sub.texts == [ds.texts[2], ds.texts[4]]
    assert ds.sample(3, seed=1).ids == ds.sample(3, seed=1).ids


def test_profile_examples():
    ds = Dataset.load(EXAMPLES / "reviews" / "reviews.csv", text_col="review", id_col="review_id")
    p = profile(ds, sample_n=10)
    assert p.rows == 400
    assert p.duplicate_texts > 0
    assert "hinglish" in p.languages
    assert p.recommended_long_text == "truncate"
    assert len(p.sample) == 10
    json.dumps(p.to_dict(), default=str)


def test_profile_long_and_multilingual():
    texts = ["word " * 3000] * 3 + ["मुझसे मार्च में दो बार शुल्क लिया गया"] * 2
    p = profile(Dataset.from_texts(texts))
    assert p.recommended_language == "multilingual"
    assert p.recommended_long_text == "long_context"
    p2 = profile(Dataset.from_texts(["word " * 40000]))
    assert p2.recommended_long_text == "chunk"
