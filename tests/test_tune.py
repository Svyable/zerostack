import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from subprocess import CompletedProcess, TimeoutExpired

from zerostack.tune import rank, sweep, csv_ints


def metrics(minimum, median, cv=.05):
    return {"decode": {"minimum_tokens_per_second": minimum,
                       "median_tokens_per_second": median,
                       "coefficient_of_variation": cv},
            "prefill": {"median_tokens_per_second": 300,
                        "coefficient_of_variation": cv}}


def row(threads, minimum, median, cv=.05):
    return {"threads": threads, "gpu_layers": 0,
            "metrics": metrics(minimum, median, cv)}


class TuningTests(unittest.TestCase):
    def test_stability_over_peak(self):
        results = [row(2, 50, 100, .25), row(4, 65, 70), row(8, 60, 90)]
        self.assertEqual([x["threads"] for x in rank(results, .15)], [4, 8])

    def test_no_stable_configuration(self):
        self.assertEqual(rank([row(2, 50, 100, .25)], .15), [])

    def test_deterministic_tie(self):
        self.assertEqual(rank([row(4, 60, 70), row(2, 60, 70)], .15)[0]["threads"], 2)

    def test_invalid_input(self):
        for value in ("1,1", "-1,2", "abc"):
            with self.assertRaises(ValueError if False else __import__("argparse").ArgumentTypeError):
                csv_ints(value)
        with self.assertRaises(ValueError):
            rank([], float("nan"))

    def test_failed_config_prevents_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp) / "bench"
            model = Path(tmp) / "test.gguf"
            bench.write_bytes(b"bench")
            model.write_bytes(b"GGUF")
            results = []
            for prompt, gen in ((32, 0), (0, 16)):
                results.append({"n_prompt": prompt, "n_gen": gen, "n_threads": 1,
                                "n_gpu_layers": 0, "n_depth": 0,
                                "samples_ts": [50, 51, 52]})
            with patch("zerostack.tune.subprocess.run", side_effect=[
                CompletedProcess([], 0, json.dumps(results).encode(), b""),
                TimeoutExpired([], 1),
            ]):
                report = sweep(str(bench), model, [1, 2], [0], 32, 16, 0, 3, 1, .15, 10)
            self.assertFalse(report["complete_sweep"])
            self.assertIsNone(report["recommended_benchmark_configuration"])
            self.assertFalse(report["quality_verified"])

    def test_sweep_size_limit(self):
        with self.assertRaises(ValueError):
            sweep("bench", "model", list(range(1, 26)), [0], 32, 16, 0, 3, 1, .15, 10)
