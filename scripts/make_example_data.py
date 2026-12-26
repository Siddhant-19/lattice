"""Generate the synthetic example datasets in examples/ (deterministic).

Each text is assembled from phrases whose attribute answers are known, so the examples ship with
correct teacher labels and the whole calibrate -> run walkthrough works out of the box.

- teacher_labels.jsonl: a 120-row teacher sample (what calibration uses).
- all_labels.jsonl: labels for every row, for the fine-tuning demo (train on the rows outside the
  teacher sample, recalibrate on the teacher sample). The texts reuse a small phrase pool, so
  fine-tuned scores on these examples are optimistic; real data is the real test.

    python scripts/make_example_data.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------------
# Reviews
# --------------------------------------------------------------------------------------------
R = {
    "delivery": ["Delivery took almost two weeks.", "Arrived a day early, really quick shipping.",
                 "The courier left it at the wrong door.", "Shipping was delayed twice without any update.",
                 "Got it the next day, fast delivery."],
    "packaging": ["The box was crushed when it arrived.", "Packaging was neat and eco-friendly.",
                  "It came in a torn plastic bag.", "Nicely packed with a thank-you note."],
    "price": ["Totally worth the money.", "Overpriced for what you get.", "Great value at this price.",
              "Too expensive compared to the store."],
    "quality_bad": ["The stitching came apart after one wash.", "Feels cheap and flimsy.",
                    "The zipper broke within a week.", "Colour faded badly after two washes."],
    "quality_good": ["The fabric feels soft and sturdy.", "Really well made, solid build."],
    "size_bad": ["Runs a full size small.", "Way too loose around the waist.", "The sleeves are too short for me.",
                 "Had to return it, the fit was too tight."],
    "size_ok": ["Fits true to size.", "The size chart was accurate."],
    "recommend": ["I would recommend it to my friends.", "Highly recommend this!",
                  "Recommended to anyone looking for one."],
    "repeat": ["This is my third time buying it.", "Will definitely buy this again.",
               "Ordered a second one for my brother."],
    "service": ["Customer support sorted my return quickly.", "The refund took a month and support never replied."],
    "filler": ["Ordered this for my sister.", "Colour is exactly as shown.", "Been using it for a month now.",
               "Bought it during the sale."],
}
HINGLISH = [
    ("Size bahut chhota hai, return karna pada.", {"sizing_issue": "yes"}, "size_fit"),
    ("Delivery bahut late thi, 10 din lag gaye.", {"mentions_delivery": "yes"}, "delivery"),
    ("Quality accha hai aur price bhi theek hai.", {"mentions_price_value": "yes"}, "product_quality"),
    ("Kapda pehli wash mein hi phat gaya, bekaar quality.", {"quality_complaint": "yes"}, "product_quality"),
]
PRODUCTS = ["hoodie", "running shoes", "kurta", "backpack", "jeans", "denim jacket", "t-shirt", "sneakers"]
TOPIC = {"delivery": "delivery", "packaging": "delivery", "price": "price_value", "quality_bad": "product_quality",
         "quality_good": "product_quality", "size_bad": "size_fit", "size_ok": "size_fit",
         "service": "customer_service", "recommend": "other", "repeat": "other", "filler": "other"}


def make_reviews(n: int, rng: random.Random) -> tuple[pd.DataFrame, list[dict]]:
    rows, labels = [], []
    for i in range(n):
        rid = f"R{i + 1:05d}"
        lab = {k: "no" for k in ("mentions_delivery", "mentions_packaging", "mentions_price_value",
                                 "quality_complaint", "sizing_issue", "would_recommend", "mentions_repeat_purchase")}
        if rng.random() < 0.06:
            text, extra, topic = rng.choice(HINGLISH)
            lab.update(extra)
            rating = 2 if "yes" in (lab["sizing_issue"], lab["quality_complaint"], lab["mentions_delivery"]) else 4
        else:
            kinds = rng.sample(["delivery", "packaging", "price", "quality_bad", "quality_good", "size_bad",
                                "size_ok", "recommend", "repeat", "service", "filler"], k=rng.choice([1, 2, 2, 3]))
            parts = [rng.choice(R[k]) for k in kinds]
            text = " ".join(parts)
            topic = TOPIC[kinds[0]]
            lab["mentions_delivery"] = "yes" if "delivery" in kinds else "no"
            lab["mentions_packaging"] = "yes" if "packaging" in kinds else "no"
            lab["mentions_price_value"] = "yes" if "price" in kinds else "no"
            lab["quality_complaint"] = "yes" if "quality_bad" in kinds else "no"
            lab["sizing_issue"] = "yes" if "size_bad" in kinds else "no"
            lab["would_recommend"] = "yes" if "recommend" in kinds else "no"
            lab["mentions_repeat_purchase"] = "yes" if "repeat" in kinds else "no"
            bad = sum(k in kinds for k in ("quality_bad", "size_bad")) + (
                "Overpriced" in text or "Too expensive" in text or "delayed" in text or "crushed" in text
                or "never replied" in text)
            rating = max(1, min(5, 5 - 2 * bad + rng.choice([0, 0, -1]))) if bad else rng.choice([4, 5, 5])
        lab["main_topic"] = topic
        rows.append({"review_id": rid, "product_name": rng.choice(PRODUCTS), "rating": rating, "review": text})
        labels.append({"id": rid, "spec": "reviews-v1", "labels": lab})
    return pd.DataFrame(rows), labels


# --------------------------------------------------------------------------------------------
# Feedback
# --------------------------------------------------------------------------------------------
F = {
    "bug": ["Coupon codes are not applying at checkout.", "UPI payments fail with error 502.",
            "The dashboard crashes when I export orders.", "Settlement report shows the wrong amounts.",
            "Refund button does nothing when clicked."],
    "feature": ["Please add an option to schedule payouts weekly.", "We need a plugin for our online store builder.",
                "Can you add multi-currency invoices?", "Please support partial refunds from the app."],
    "many": ["All my customers are seeing this.", "Many users have complained about it.",
             "None of our buyers can complete payment."],
    "wide": ["It happens on every checkout since the last update.", "This always fails on mobile.",
             "It has been broken for everyone since yesterday."],
    "single": ["Order #48213 was charged twice.", "One customer's refund for order 99812 is stuck.",
               "Payment ID pay_77Q1 shows as failed but the money was debited."],
    "competitor": ["PayFast already offers this.", "Cashly does this out of the box."],
    "churn": ["If this is not fixed this week we will move to another provider.", "We are cancelling our plan.",
              "Seriously considering switching away."],
    "praise": ["Love the new dashboard design.", "Support was quick and helpful last time."],
    "question": ["How do I change my settlement bank account?", "Where can I download GST invoices?"],
}


def make_feedback(n: int, rng: random.Random) -> tuple[pd.DataFrame, list[dict]]:
    rows, labels = [], []
    for i in range(n):
        fid = f"F{i + 1:05d}"
        primary = rng.choice(["bug", "bug", "bug", "feature", "feature", "praise", "question", "single_bug"])
        kinds: list[str] = []
        if primary == "single_bug":
            kinds = ["single"]
        else:
            kinds = [primary]
            if primary == "bug":
                kinds += rng.sample(["many", "wide", "single", "churn", "competitor"], k=rng.choice([0, 1, 1, 2]))
            elif primary == "feature":
                kinds += rng.sample(["competitor", "churn", "many"], k=rng.choice([0, 0, 1]))
        if "single" in kinds:
            kinds = [k for k in kinds if k not in ("many", "wide")]
        text = " ".join(rng.choice(F[k]) for k in kinds)
        is_bug = "yes" if primary in ("bug", "single_bug") else "no"
        lab = {
            "is_bug": is_bug,
            "is_feature_request": "yes" if primary == "feature" else "no",
            "mentions_multiple_customers": "yes" if "many" in kinds else "no",
            "describes_product_wide_behaviour": "yes" if "wide" in kinds else "no",
            "single_order_incident": "yes" if "single" in kinds else "no",
            "mentions_competitor": "yes" if "competitor" in kinds else "no",
            "churn_risk_language": "yes" if "churn" in kinds else "no",
        }
        systemic = is_bug == "yes" and ("many" in kinds or "wide" in kinds)
        lab["urgency"] = ("critical" if systemic and "churn" in kinds else "high" if systemic
                          else "medium" if is_bug == "yes" or "churn" in kinds else "low")
        rows.append({"ticket_id": fid, "merchant_tier": rng.choice(["small", "small", "mid", "enterprise"]),
                     "channel": rng.choice(["email", "chat", "app"]), "feedback": text})
        labels.append({"id": fid, "spec": "feedback-v1", "labels": lab})
    return pd.DataFrame(rows), labels


def write(name: str, df: pd.DataFrame, labels: list[dict], n_labels: int, rng: random.Random) -> None:
    d = ROOT / "examples" / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    chosen = sorted(rng.sample(range(len(labels)), n_labels))
    with open(d / "teacher_labels.jsonl", "w", encoding="utf-8") as f:
        for i in chosen:
            f.write(json.dumps(labels[i], ensure_ascii=False) + "\n")
    with open(d / "all_labels.jsonl", "w", encoding="utf-8") as f:
        for lab in labels:
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    print(f"examples/{name}: {len(df)} rows, {n_labels} teacher labels")


def main(argv: list[str]) -> None:
    rng = random.Random(7)
    df, labels = make_reviews(400, rng)
    write("reviews", df, labels, 120, rng)
    df, labels = make_feedback(300, rng)
    write("feedback", df, labels, 120, rng)


if __name__ == "__main__":
    main(sys.argv[1:])
