import json
import unittest
from zerostack.quality import CASES, score, unique_object


def correct():
    return {key: json.dumps(answer) if isinstance(answer, dict) else answer
            for key, (_, answer) in CASES.items()}


class QualityTests(unittest.TestCase):
    def test_perfect_public_score_is_not_frontier_evidence(self):
        result = score(correct())
        self.assertEqual(result["passed"], 10)
        self.assertTrue(result["development_gate_pass"])
        self.assertFalse(result["held_out_quality_verified"])
        self.assertFalse(result["frontier_quality_verified"])

    def test_abstention_is_mandatory(self):
        values = correct()
        values["abstention"] = "2 kg"
        self.assertFalse(score(values)["development_gate_pass"])

    def test_no_cherry_picking(self):
        values = correct()
        del values["logic"]
        with self.assertRaises(ValueError):
            score(values)

    def test_duplicate_json_keys(self):
        values = correct()
        values["format"] = '{"status":"bad","status":"ok"}'
        self.assertFalse(score(values)["case_results"]["format"])
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=unique_object)

    def test_below_threshold(self):
        values = correct()
        values["logic"] = "yes"
        values["arithmetic"] = "0"
        self.assertFalse(score(values)["development_gate_pass"])
