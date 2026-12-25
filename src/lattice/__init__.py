"""Lattice: turn raw text into a table of calibrated, mostly yes/no attributes with Laya.

    from lattice import Spec, Dataset, Tagger, calibrate

    spec = Spec.load("feedback-v1.yaml")
    ds = Dataset.load("feedback.csv", text_col="feedback")
    tagger = Tagger(spec)
    calibrate(tagger, ds, labels="teacher_labels.jsonl", out="calibration.json")
    tagger = Tagger(spec, calibration="calibration.json")
    tagger.tag_file(ds, out="feedback_tagged.csv")
    tagger.tag("Checkout keeps failing on UPI for everyone")
"""

__version__ = "0.1.0"

from lattice.calibrate import Calibration, calibrate, teacher_sample  # noqa: E402
from lattice.data import Dataset, profile  # noqa: E402
from lattice.spec import Attribute, Spec, SpecError  # noqa: E402
from lattice.tagger import Tagger  # noqa: E402

__all__ = [
    "Attribute",
    "Calibration",
    "Dataset",
    "Spec",
    "SpecError",
    "Tagger",
    "__version__",
    "calibrate",
    "profile",
    "teacher_sample",
]
