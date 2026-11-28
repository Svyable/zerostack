import copy
import unittest

from zerostack.benchmark import summarize


def rows():
    return [
        {"n_prompt": 512, "n_gen": 0, "n_threads": 8, "n_gpu_layers": 0,
         "n_depth": 4096, "samples_ts": [300, 400, 500]},
        {"n_prompt": 0, "n_gen": 128, "n_threads": 8, "n_gpu_layers": 0,
         "n_depth": 4096, "samples_ts": [20, 30, 40]},
    ]


class BenchmarkTests(unittest.TestCase):
    def summarize(self, value):
        return summarize(value, 512, 128, 3, 8, 0, 4096)

    def test_separate_workloads_and_variation(self):
        result = self.summarize(rows())
        self.assertEqual(result["prefill"]["median_tokens_per_second"], 400)
        self.assertEqual(result["decode"]["median_tokens_per_second"], 30)
        self.assertEqual(result["decode"]["minimum_tokens_per_second"], 20)
        self.assertAlmostEqual(result["decode"]["coefficient_of_variation"], 1 / 3)

    def test_invalid_and_incomplete_samples(self):
        for samples in ([20, 30], [20, float("nan"), 40], [20, 0, 40], [True, 30, 40]):
            value = rows()
            value[1]["samples_ts"] = samples
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                self.summarize(value)

    def test_wrong_context_or_offload(self):
        for field in ("n_depth", "n_gpu_layers", "n_threads"):
            value = rows()
            value[1][field] = 999
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.summarize(value)

    def test_duplicate_workload(self):
        value = rows()
        value[1] = copy.deepcopy(value[0])
        with self.assertRaises(ValueError):
            self.summarize(value)
