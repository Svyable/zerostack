import copy
import unittest
from zerostack.select_model import select, GIB


def candidate(name="strong", accuracy=.95, speed=30, memory=6):
    identity = {"model_sha256": "a"*64, "runtime_sha256": "b"*64,
                "configuration_sha256": "c"*64}
    return {"id": name, **identity, "license": "Apache-2.0", "license_reviewed": True,
            "quality": {**identity, "suite": "test-v1", "accuracy": accuracy,
                        "complete": True, "critical_pass": True},
            "performance": {**identity, "device_profile": "device-1",
                            "context_tokens": 4096, "peak_memory_bytes": memory*GIB,
                            "repetitions": 5, "median_decode_tps": speed,
                            "minimum_decode_tps": speed*.8}}


class ModelSelectionTests(unittest.TestCase):
    def choose(self, rows):
        return select(rows, 8*GIB, "device-1", "test-v1", 4096)

    def test_quality_before_speed(self):
        result = self.choose([candidate("fast", .91, 90), candidate()])
        self.assertEqual(result["selected"], "strong")
        self.assertFalse(result["evidence_independently_verified"])

    def test_memory_and_quality_floor(self):
        result = self.choose([candidate("huge", memory=10), candidate("weak", .8, 100)])
        self.assertIsNone(result["selected"])
        self.assertEqual(len(result["rejected"]), 2)

    def test_sustained_speed_breaks_quality_tie(self):
        self.assertEqual(self.choose([candidate("slow"), candidate("fast", speed=60)])["selected"], "fast")

    def test_wrong_context_or_suite_rejected(self):
        row = candidate()
        row["performance"]["context_tokens"] = 8192
        row["quality"]["suite"] = "other"
        self.assertIsNone(self.choose([row])["selected"])

    def test_missing_license_or_critical_gate_rejected(self):
        row = candidate()
        row["license_reviewed"] = False
        row["quality"]["critical_pass"] = False
        self.assertIsNone(self.choose([row])["selected"])

    def test_identity_mismatch_invalidates_submission(self):
        row = candidate()
        row["performance"]["configuration_sha256"] = "d"*64
        with self.assertRaises(ValueError):
            self.choose([row])

    def test_invalid_numbers_and_duplicate_ids(self):
        row = candidate()
        row["performance"]["median_decode_tps"] = float("inf")
        with self.assertRaises(ValueError):
            self.choose([row])
        with self.assertRaises(ValueError):
            self.choose([candidate(), copy.deepcopy(candidate())])

    def test_insufficient_repetitions(self):
        row = candidate()
        row["performance"]["repetitions"] = 2
        self.assertIsNone(self.choose([row])["selected"])
