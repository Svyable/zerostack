import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from zerostack import cli, hardware, report

GIB = 1024 ** 3
MEMINFO = "MemTotal:       16384000 kB\nMemFree:        1000 kB\nMemAvailable:   8192000 kB\n"
CPUINFO = """processor\t: 0
model name\t: Example CPU 9000
flags\t\t: fpu avx avx2 fma avx512f
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: Example CPU 9000
flags\t\t: fpu avx avx2 fma avx512f
physical id\t: 0
core id\t\t: 0

processor\t: 2
physical id\t: 0
core id\t\t: 1
"""
ARM = "processor\t: 0\nFeatures\t: fp asimd asimddp i8mm sve\n\n"


def benchmark_json():
    metric = {"tokens": 512, "median_tokens_per_second": 120.0, "minimum_tokens_per_second": 110.0,
              "model_type": "llama 135M Q4_K - Medium"}
    return {"schema": 1, "model_sha256": "a" * 64, "repetitions": 5, "threads": 4, "gpu_layers": 0,
            "context_depth": 0, "metrics": {"prefill": metric, "decode": dict(metric, tokens=128)}}


class HardwareTests(unittest.TestCase):
    def test_linux_parsers(self):
        self.assertEqual(hardware.linux_memory(MEMINFO), (16384000 * 1024, 8192000 * 1024))
        name, flags, cores = hardware.linux_cpu(CPUINFO)
        self.assertEqual((name, cores), ("Example CPU 9000", 2))
        self.assertEqual(flags, ["avx", "avx2", "avx512f", "fma"])
        self.assertEqual(hardware.linux_cpu(ARM)[1], ["asimd", "asimddp", "i8mm", "sve"])
        self.assertEqual(hardware.linux_memory(""), (None, None))

    def test_gpu_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for card, vendor, vram in (("card0", "0x1002", "17163091968"), ("card1", "0x1af4", ""),
                                       ("card0-HDMI-A-1", "0x1002", "")):
                device = Path(tmp) / card / "device"
                device.mkdir(parents=True)
                (device / "vendor").write_text(vendor + "\n")
                if vram:
                    (device / "mem_info_vram_total").write_text(vram)
            self.assertEqual(hardware.linux_gpus(tmp), [{"vendor": "amd", "vram_bytes": 17163091968}])

    def test_reserve_and_budget_policy(self):
        self.assertEqual(hardware.reserve_bytes(8 * GIB), 4 * GIB)
        self.assertEqual(hardware.reserve_bytes(64 * GIB), 16 * GIB)
        info = hardware.detect()
        self.assertFalse(info["measured_inference"])
        if info["memory_total_bytes"]:
            self.assertLess(info["inference_budget_bytes"], info["memory_total_bytes"])

    def test_detect_never_spawns_processes(self):
        with patch("subprocess.Popen", side_effect=AssertionError("spawned")), \
             patch("subprocess.run", side_effect=AssertionError("spawned")):
            hardware.detect()

    def test_profile_is_stable_and_labeled(self):
        info = {"os": "Darwin", "architecture": "arm64", "cpu": "Apple M4", "logical_cpus": 10,
                "memory_total_bytes": 24 * GIB, "gpus": []}
        self.assertEqual(hardware.profile_id(info), hardware.profile_id(dict(info)))
        self.assertTrue(hardware.profile_id(info).startswith("darwin-arm64-24gib-"))


class CardTests(unittest.TestCase):
    def info(self, total=16 * GIB):
        return {"device_profile": "linux-x86_64-16gib-x", "os": "Linux", "os_release": "6",
                "architecture": "x86_64", "cpu": "Example", "logical_cpus": 8, "physical_cores": 4,
                "cpu_features": ["avx2"], "memory_total_bytes": total,
                "inference_budget_bytes": total and total - hardware.reserve_bytes(total), "gpus": []}

    def test_measured_and_estimated_kept_apart(self):
        text = report.card(self.info(), 4096, [benchmark_json()],
                           {"quality": {"passed": 9, "total": 10, "suite": "public-development-v1"}})
        measured, estimated = text.split("## Estimated (not measured)")
        self.assertIn("| decode | 128 | 120.0 | 110.0 |", measured)
        self.assertIn("9/10", measured)
        self.assertIn("14B at Q5_K_M", estimated)
        self.assertIn("not certified", text)

    def test_no_measurements_and_unknown_memory(self):
        text = report.card(self.info(None))
        self.assertIn("No measurements supplied", text)
        self.assertIn("no sizing estimate", text)
        with self.assertRaises(ValueError):
            report.card(self.info(), benchmarks=[{"schema": 2}])


class CommandTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_plan_with_override(self):
        code, out, _ = self.run_cli("plan", "--memory-gib", "12", "--context", "8192")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["recommended"]["tier"], "14B")
        self.assertEqual(self.run_cli("plan", "--memory-gib", "-1")[0], 2)

    def test_hardware_and_card_commands(self):
        self.assertEqual(self.run_cli("hardware", "--json")[0], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.json"
            path.write_text(json.dumps(benchmark_json()), encoding="utf-8")
            code, out, _ = self.run_cli("card", "--benchmark", str(path))
        self.assertEqual(code, 0)
        self.assertIn("## Measured", out)

    def test_index_search_and_fit(self):
        from tests import gguf_fixture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "docs"
            root.mkdir()
            (root / "a.md").write_text("the quarterly roadmap mentions lattice proofs", encoding="utf-8")
            out_file = Path(tmp) / "idx.json"
            self.assertEqual(self.run_cli("index", "--root", str(root), "--out", str(out_file))[0], 0)
            code, out, _ = self.run_cli("search", "--index", str(out_file), "lattice")
            self.assertEqual(json.loads(out)[0]["path"], "a.md")
            model = gguf_fixture.write(Path(tmp) / "m.gguf", gguf_fixture.llama_like())
            code, out, _ = self.run_cli("fit", "--model", str(model), "--memory-gib", "1", "--context", "1024")
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["fits"])
            self.assertEqual(self.run_cli("fit", "--model", str(root / "a.md"), "--memory-gib", "1")[0], 2)

    def test_ask_requires_server_backend(self):
        with patch("shutil.which", return_value=None):
            code, _, err = self.run_cli("ask", "--model", "missing.gguf", "hi")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
