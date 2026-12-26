"""M0 spike: is Laya good enough on *your* data? (PRD §14, M0)

Runs a spec over ~200 labelled rows with the real model, measures CPU latency (one text at a time
and batched), then calibrates against the labels and applies the go/no-go rule:

    GO if at least half the questions reach >= 85% accepted-accuracy at >= 60% coverage
    after a temperature fit, with balanced accuracy >= 0.75 (so a question that only ever
    answers "no" cannot pass on accuracy alone).

Usage (needs `pip install -e ".[laya]"` and network access to huggingface.co the first time):

    python spike/m0_spike.py examples/feedback/feedback.csv examples/feedback/feedback-v1.yaml \\
        --labels examples/feedback/teacher_labels.jsonl --text-col feedback --id-col ticket_id \\
        --out docs/m0-spike-results.md

Writes a Markdown report (and a JSON next to it) to paste into docs/m0-spike.md.
To compare wordings of the 'false' option, run it again with --no-desc.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from lattice import Dataset, Spec, Tagger
from lattice.backends import laya as laya_backend
from lattice.calibrate import Targets, calibrate


def _markdown(df) -> str:
    def cell(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("spec")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--text-col")
    ap.add_argument("--id-col")
    ap.add_argument("-n", type=int, default=200, help="labelled rows to use")
    ap.add_argument("--latency-rows", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-desc", help="override the description of the 'false' option of yes/no questions")
    ap.add_argument("--out", default="m0-spike-results.md")
    a = ap.parse_args()

    if a.no_desc:
        laya_backend.NO_DESC = a.no_desc

    spec = Spec.load(a.spec)
    ds = Dataset.load(a.data, text_col=a.text_col, id_col=a.id_col)
    tagger = Tagger(spec, backend="laya", device=a.device, batch_size=a.batch_size)

    t0 = time.perf_counter()
    tagger.warmup()
    load_s = time.perf_counter() - t0

    # Latency: one text per call (the real-time path), then batched.
    texts = ds.texts[: a.latency_rows]
    single = []
    for t in texts:
        s = time.perf_counter()
        tagger.tag(t)
        single.append(time.perf_counter() - s)
    s = time.perf_counter()
    tagger.tag_many(texts)
    batched_per_row = (time.perf_counter() - s) / max(len(texts), 1)

    # Accuracy vs labels with calibration (go/no-go).
    from lattice.calibrate import load_labels

    labels, _ = load_labels(a.labels, spec)
    labels = dict(list(labels.items())[: a.n])
    go_targets = Targets(trusted_accuracy=0.85, trusted_coverage=0.60)
    rep = calibrate(tagger, ds, labels, targets=go_targets)
    table = rep.table()
    passing = int((table["status"] == "trusted").sum())
    go = passing >= len(table) / 2

    result = {
        "spec": spec.spec, "rows_labelled": rep.calibration.n_labels, "questions": len(table),
        "device": a.device, "backend": tagger.backend.info(),
        "no_desc": laya_backend.NO_DESC,
        "load_seconds": round(load_s, 1),
        "latency_single_s": {"median": round(statistics.median(single), 3), "max": round(max(single), 3)},
        "latency_batched_s_per_row": round(batched_per_row, 3),
        "est_5000_rows_min": round(5000 * batched_per_row / 60, 1),
        "passing_questions": passing, "go": go,
        "per_question": table.to_dict(orient="records"),
        "warnings": rep.warnings,
    }
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str))
    md = [f"# M0 spike: {spec.spec}", "",
          f"- Labelled rows: {result['rows_labelled']} · questions: {result['questions']} · device: {a.device}",
          f"- Load: {result['load_seconds']} s · real-time tag(): median {result['latency_single_s']['median']} s "
          f"(max {result['latency_single_s']['max']} s) · batched: {result['latency_batched_s_per_row']} s/row "
          f"→ 5,000 rows ≈ {result['est_5000_rows_min']} min",
          f"- yes/no encoding: `true` = the question's statement, `false` = `{laya_backend.NO_DESC}`",
          f"- **{'GO' if go else 'NO-GO'}**: {passing}/{len(table)} questions reach ≥ 85% accepted-accuracy at "
          "≥ 60% coverage and balanced accuracy ≥ 0.75 after temperature fit", "", _markdown(table), ""]
    md += [f"- warning: {w}" for w in rep.warnings]
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
