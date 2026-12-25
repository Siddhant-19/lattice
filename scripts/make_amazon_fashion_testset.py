"""Build a real-review test set from Amazon Reviews 2023 (Amazon_Fashion), for fine-tuning tests.

The examples in examples/ are synthetic and reuse sentences, so they cannot show whether fine-tuning
helps. This script takes real reviews instead: it downloads a few fixed byte ranges of the pinned
Amazon_Fashion file from the Hugging Face Hub (McAuley Lab, "Bridging Language and Items for
Retrieval and Recommendation", 2024; research use), keeps English-looking reviews of a useful length,
drops duplicates and samples a fixed number with a fixed seed, so every run gives the same file.

    python scripts/make_amazon_fashion_testset.py OUT_DIR [--rows 1500]

Writes OUT_DIR/reviews.csv with columns review_id, rating, review (title + text). Keep OUT_DIR outside
this repository: the review texts are not redistributed here. Labels (by id) and results live in
docs/amazon-fashion/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "McAuley-Lab/Amazon-Reviews-2023"
REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
FILE = "raw/review_categories/Amazon_Fashion.jsonl"
FILE_SIZE = 1_051_324_731
SLICES = 10
SLICE_BYTES = 1_000_000
SEED = 7


def fetch_slice(start: int, length: int) -> list[dict]:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILE}"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read().decode("utf-8", errors="replace")
    lines = raw.split("\n")[1:-1]  # drop the partial first and last lines
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def review_text(r: dict) -> str:
    title, text = (r.get("title") or "").strip(), (r.get("text") or "").strip()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if title and title.lower() not in text.lower() and not re.fullmatch(r"(one|two|three|four|five) stars?", title,
                                                                        re.I):
        text = f"{title.rstrip('.!')}. {text}"
    return text


def looks_english(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.97


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--rows", type=int, default=1500)
    args = ap.parse_args(argv)
    rows, seen = [], set()
    for k in range(SLICES):
        start = int(FILE_SIZE * k / SLICES)
        for r in fetch_slice(start, SLICE_BYTES):
            t = review_text(r)
            words = len(t.split())
            key = t.lower()
            if not (12 <= words <= 200) or not looks_english(t) or key in seen:
                continue
            seen.add(key)
            rid = hashlib.sha1(f"{r.get('user_id')}|{r.get('parent_asin')}|{r.get('timestamp')}".encode()).hexdigest()
            rows.append({"review_id": rid[:12], "rating": int(r.get("rating") or 0), "review": t})
        print(f"slice {k + 1}/{SLICES}: {len(rows)} usable reviews so far", file=sys.stderr)
    random.Random(SEED).shuffle(rows)
    df = pd.DataFrame(rows[: args.rows])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "reviews.csv", index=False)
    print(f"wrote {args.out_dir / 'reviews.csv'}: {len(df)} reviews; ratings "
          f"{df['rating'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1:])
