from pathlib import Path
import struct
import tempfile
import unittest

from tests import gguf_fixture
from zerostack import fit, gguf

GIB = 1024 ** 3


class GGUFTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_metadata_and_kv_shape(self):
        path = gguf_fixture.write(self.root / "m.gguf", gguf_fixture.llama_like())
        version, tensors, meta = gguf.read_metadata(path)
        self.assertEqual((version, tensors), (3, 0))
        self.assertEqual(meta["tokenizer.ggml.tokens"], {"array_length": 2000})
        info = gguf.architecture(meta)
        # 4 layers * 2 KV heads * (32 + 32) dims * 2 bytes (f16)
        self.assertEqual(info["kv_bytes_per_token_f16"], 4 * 2 * 64 * 2)
        self.assertEqual(info["training_context"], 2048)

    def test_per_layer_heads_and_attention_free_layers(self):
        meta = gguf_fixture.llama_like(layers=3)
        meta["llama.attention.head_count"] = [8, 0, 8]
        meta["llama.attention.head_count_kv"] = [2, 0, 4]
        info = gguf.architecture(gguf.read_metadata(gguf_fixture.write(self.root / "h.gguf", meta))[2])
        self.assertEqual(info["kv_bytes_per_token_f16"], (2 + 4) * 64 * 2)

    def test_malformed_files_rejected(self):
        bad = [b"NOPE" + b"\0" * 20,
               b"GGUF" + struct.pack("<IQQ", 1, 0, 0),
               b"GGUF" + struct.pack("<IQQ", 3, 0, 5),  # truncated
               b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40)]
        for i, data in enumerate(bad):
            path = self.root / ("bad%d.gguf" % i)
            path.write_bytes(data)
            with self.subTest(i=i), self.assertRaises(ValueError):
                gguf.read_metadata(path)

    def test_duplicate_key_rejected(self):
        path = self.root / "dup.gguf"
        entry = gguf_fixture._string("a") + gguf_fixture._value(1)
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + entry + entry)
        with self.assertRaises(ValueError):
            gguf.read_metadata(path)

    def test_truncated_skipped_arrays_rejected(self):
        # The final metadata entry must be checked even when its data is skipped.
        for values in ([1] * 2000, ["token"] * 2000):
            path = gguf_fixture.write(self.root / "truncated.gguf", {"array": values})
            path.write_bytes(path.read_bytes()[:-1])
            with self.subTest(element=type(values[0]).__name__), self.assertRaises(ValueError):
                gguf.read_metadata(path)

    def test_recurrent_model_has_no_kv_estimate(self):
        meta = {"general.architecture": "mamba", "mamba.block_count": 4, "mamba.embedding_length": 256}
        path = gguf_fixture.write(self.root / "ssm.gguf", meta, padding=1024)
        result = fit.fit_file(path, GIB, 4096)
        self.assertIsNone(result["fits"])
        self.assertTrue(result["notes"])


class FitTests(unittest.TestCase):
    def test_file_fit_uses_real_size_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = gguf_fixture.write(Path(tmp) / "m.gguf", gguf_fixture.llama_like(), padding=4096)
            small = fit.fit_file(path, 600 * 1024 ** 2, 1024)
            self.assertTrue(small["fits"])
            self.assertEqual(small["kv_cache_bytes"], 1024 * 1024)  # 1 KiB per token
            self.assertFalse(fit.fit_file(path, 100, 1024)["fits"])
            self.assertIn("training context", " ".join(fit.fit_file(path, GIB, 4096)["notes"]))
            self.assertTrue(small["estimate"])
            self.assertFalse(small["measured"])

    def test_kv_quantization_shrinks_cache(self):
        f16 = fit.estimate(1e9, 128 * 1024, 8192)["kv_cache_bytes"]
        q8 = fit.estimate(1e9, 128 * 1024, 8192, "q8_0")["kv_cache_bytes"]
        self.assertEqual(f16, 1024 ** 3)  # Llama-3-8B-like shape: 1 GiB at 8K context
        self.assertLess(q8, f16)
        with self.assertRaises(ValueError):
            fit.estimate(1e9, 1, 8192, "q2")

    def test_plan_prefers_larger_tier(self):
        result = fit.plan(12 * GIB, 8192)
        self.assertEqual(result["recommended"]["tier"], "14B")
        self.assertNotEqual(result["recommended"]["quant"], "F16")
        self.assertEqual(fit.plan(48 * GIB, 8192)["recommended"]["tier"], "70B")
        self.assertIsNone(fit.plan(GIB // 4, 4096)["recommended"])
        self.assertFalse(result["measured"])
        with self.assertRaises(ValueError):
            fit.plan(0, 4096)

    def test_longer_context_never_fits_more(self):
        short = {(r["tier"], r["quant"]) for r in fit.plan(16 * GIB, 2048)["rows"] if r["fits"]}
        long = {(r["tier"], r["quant"]) for r in fit.plan(16 * GIB, 65536)["rows"] if r["fits"]}
        self.assertTrue(long <= short)


if __name__ == "__main__":
    unittest.main()
