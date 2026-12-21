import math
import unittest

from hr_attrition.service import resolve_model, validate
from hr_attrition.tracing import Tracer
from pathlib import Path
import tempfile


BUNDLE = {
    "numeric": ["age", "uses_ai_tools_at_work"],
    "categorical": ["work_mode"],
    "ranges": {
        "age": {"min": 18.0, "max": 60.0},
        "uses_ai_tools_at_work": {"min": 0.0, "max": 1.0},
    },
    "choices": {"work_mode": ["Hybrid", "Onsite", "Remote"]},
}


def row(**extra):
    payload = {"age": 30, "uses_ai_tools_at_work": 1, "work_mode": "Remote"}
    payload.update(extra)
    return payload


class ValidateTests(unittest.TestCase):
    def test_accepts_a_known_row(self):
        clean = validate(row(), BUNDLE)
        self.assertEqual(clean["work_mode"], "Remote")
        self.assertEqual(clean["uses_ai_tools_at_work"], 1.0)

    def test_rejects_unknown_field(self):
        with self.assertRaises(ValueError):
            validate(row(note="x"), BUNDLE)

    def test_rejects_unknown_level(self):
        with self.assertRaises(ValueError):
            validate(row(work_mode="Ship"), BUNDLE)

    def test_rejects_bool_and_nan(self):
        with self.assertRaises(ValueError):
            validate(row(age=True), BUNDLE)
        with self.assertRaises(ValueError):
            validate(row(age=math.nan), BUNDLE)

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            validate(row(age=120), BUNDLE)


class PathTests(unittest.TestCase):
    def test_rejects_escape(self):
        for relative in ("../train.csv", "/etc/passwd", "runs/../../config.py", "runs/x/model.pkl"):
            with self.assertRaises(RuntimeError):
                resolve_model(relative)


class TraceTests(unittest.TestCase):
    def test_rejects_raw_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            tracer = Tracer(Path(folder) / "t.jsonl", "run")
            with self.assertRaises(RuntimeError):
                tracer.event("predict", payload={"age": 30})


if __name__ == "__main__":
    unittest.main()
