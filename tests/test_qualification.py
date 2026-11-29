import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import qualify


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.backend = root / "trusted backend"
        self.model = root / "sample.gguf"
        self.backend.write_bytes(b"backend")
        self.model.write_bytes(b"GGUFmodel")
        self.args = [
            "--backend", str(self.backend), "--backend-sha256", qualify.digest(self.backend),
            "--model", str(self.model), "--model-sha256", qualify.digest(self.model),
        ]

    def test_digest(self):
        self.assertEqual(qualify.digest(self.model), hashlib.sha256(b"GGUFmodel").hexdigest())

    def test_modified_model_refused(self):
        self.model.write_bytes(b"changed")
        with patch.object(qualify.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                qualify.main(self.args)
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_report_does_not_overclaim(self):
        output = io.StringIO()
        with patch.object(qualify.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, b"synthetic output", b"")) as run, contextlib.redirect_stdout(output):
            self.assertEqual(qualify.main(self.args), 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["process_smoke_pass"])
        self.assertFalse(result["generation_verified"])
        self.assertFalse(result["network_isolation_verified"])
        self.assertNotIn("synthetic output", output.getvalue())
        self.assertIn("zerostack", run.call_args.args[0])

    def test_empty_output_fails(self):
        with patch.object(qualify.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, b"", b"")), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(qualify.main(self.args), 1)


if __name__ == "__main__":
    unittest.main()
