"""Compare yes/no encodings for Laya on labelled example rows (raw accuracy + macro-F1, no calibration).

Usage (from the repo root, with the `laya` extra installed):

    python spike/compare_yes_no_encodings.py feedback feedback ticket_id 60
    python spike/compare_yes_no_encodings.py reviews review_text review_id 60

Results from M0 are in docs/m0-spike.md. Variant G is what Lattice ships.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import lattice.backends.laya as LB
from lattice import Dataset, Spec
from lattice.calibrate import load_labels, macro_f1

ROOT = Path(__file__).resolve().parent.parent
ex, textcol, idcol, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
spec = Spec.load(ROOT / f"examples/{ex}/{ex}-v1.yaml")
spec = spec.model_copy(update={"attributes": [a for a in spec.attributes if a.type == "yes_no"], "derived": [],
                               "language": "en"})
ds = Dataset.load(ROOT / f"examples/{ex}/{ex}.csv", text_col=textcol, id_col=idcol)
labels, _ = load_labels(ROOT / f"examples/{ex}/teacher_labels.jsonl", spec)
ids = list(labels)[:n]
pos = {r: i for i, r in enumerate(ds.ids)}
sub = ds.subset([pos[r] for r in ids])

GENERIC_YES = "Yes: the text clearly says or shows this."
GENERIC_NO = "No: the text does not say or show this, or it is not mentioned."


def q(a):  # statement as written
    return a.question + (f" ({a.hint})" if a.hint else "")

VARIANTS = {
    "A_generic": lambda a: {"type": "choice", "instructions": q(a),
                            "criteria": {"yes": GENERIC_YES, "no": GENERIC_NO}},
    "B_statement_in_yes": lambda a: {"type": "choice", "instructions": "Is this statement true for the text?",
                                     "criteria": {"yes": q(a), "no": "The text does not say this."}},
    "C_both": lambda a: {"type": "choice", "instructions": q(a),
                         "criteria": {"yes": "True: " + a.question, "no": "False: the text does not say this."}},
    "D_true_false_keys": lambda a: {"type": "choice", "instructions": q(a) + " True or false?",
                                    "criteria": {"true": "the text says this", "false": "the text does not say this"}},
    "E_noul": lambda a: {"type": "noul", "instructions": q(a)},
    "F_true_false_statement": lambda a: {"type": "choice", "instructions": "Is this statement true for the text? " + q(a),
                                         "criteria": {"true": a.question, "false": "The text does not say this."}},
    "G_true_false_q_instr": lambda a: {"type": "choice", "instructions": q(a),
                                       "criteria": {"true": a.question, "false": "The text does not say this."}},
}
backend = LB.LayaBackend(device="cpu", batch_size=16)
backend.load()
router = backend._router
states = sub.states([])
res = {}
for name, fn in VARIANTS.items():
    qs = {a.id: fn(a) for a in spec.attributes}
    t = time.perf_counter()
    out = router.predict_batch([{"state": s, "questions": qs, "model": "english"} for s in states],
                               batch_size=16, sort_by_length=True)
    secs = (time.perf_counter() - t) / len(states)
    accs, f1s = {}, []
    for a in spec.attributes:
        y, p = [], []
        for j, rid in enumerate(ids):
            if a.id not in labels[rid]:
                continue
            ans = out[j]["answers"][a.id]
            if name == "E_noul":
                pyes = ans["noul"]
            elif name.startswith(("D_", "F_", "G_")):
                pyes = ans["probabilities"]["true"]
            else:
                pyes = ans["probabilities"]["yes"]
            y.append(1 if labels[rid][a.id] == "yes" else 0)
            p.append(1 if pyes >= 0.5 else 0)
        y, p = np.array(y), np.array(p)
        accs[a.id] = round(float((y == p).mean()), 2)
        f1s.append(macro_f1(p, y, 2))
    res[name] = {"mean_acc": round(float(np.mean(list(accs.values()))), 3), "mean_macro_f1": round(float(np.mean(f1s)), 3),
                 "s_per_row": round(secs, 2), "acc": accs}
    print(name, json.dumps(res[name]), flush=True)
