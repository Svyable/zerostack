import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zerostack import compare_models as cm
from zerostack.quality import CASES
import json


class FakeSession:
    calls = []

    def __init__(self, backend, model, context, gpu_layers, timeout):
        self.model = model
        self.calls.append(model)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def generate(self, prompt, tokens):
        answer = next(answer for question, answer in CASES.values() if question == prompt)
        if self.model == "b" and prompt == CASES["abstention"][0]:
            answer = "invented"
        return {"answer": json.dumps(answer) if isinstance(answer, dict) else answer,
                "completion_tokens": 3, "finish_reason": "stop"}


class ComparisonTests(unittest.TestCase):
    def test_paired_order_and_quality(self):
        FakeSession.calls = []
        rows = [{"id": name, "backend": "exe", "model": name, "gpu_layers": 0}
                for name in ("a", "b")]
        report = cm.compare(rows, session_factory=FakeSession)
        self.assertEqual(FakeSession.calls, ["a", "b", "b", "a", "a", "b"])
        a, b = report["candidates"]
        self.assertEqual(len(a["trials"]), 3)
        self.assertEqual(len(a["trials"][0]["cases"]), len(CASES))
        self.assertTrue(a["development_gate_pass_all_trials"])
        self.assertFalse(b["development_gate_pass_all_trials"])
        self.assertEqual(b["minimum_correct"], 9)
        self.assertNotIn("model", a)
        self.assertFalse(report["release_qualification"])
        self.assertFalse(report["peak_memory_measured"])

    def test_reject_short_or_invalid_runs(self):
        for kwargs in ({"repeats": 2}, {"context": 128, "tokens": 128}, {"timeout": 0}):
            with self.assertRaises(ValueError):
                cm.compare([], **kwargs)

    def test_verify_local_model(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "sample.gguf"
            model.write_bytes(b"GGUFtest")
            expected = hashlib.sha256(model.read_bytes()).hexdigest()
            self.assertEqual(cm.verified_file(str(model), expected), model.resolve())
            with self.assertRaises(ValueError):
                cm.verified_file(str(model), "0" * 64)

    def test_preflight_all_candidates(self):
        row = {"id": "a", "backend": "exe", "model": "model", "backend_sha256": "a"*64,
               "model_sha256": "b"*64, "license": "Apache-2.0", "model_revision": "rev",
               "backend_revision": "rev"}
        with patch.object(cm, "verified_file") as verify:
            with self.assertRaises(ValueError):
                cm.prepare([row, dict(row)])
            self.assertEqual(verify.call_count, 2)
        with self.assertRaises(ValueError):
            cm.prepare([dict(row, gpu_layers=True), dict(row, id="b")])
