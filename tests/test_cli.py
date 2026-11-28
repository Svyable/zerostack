import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from zerostack import cli


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.model = root / "local model.gguf"
        self.model.write_bytes(b"GGUF")
        self.prompt = root / "private prompt.txt"
        self.prompt.write_text("private text", encoding="utf-8")
        self.args = ["run", "--model", str(self.model), "--prompt-file", str(self.prompt)]
        self.backend = str(root / "llama-cli.exe")

    def test_local_command(self):
        with patch.object(cli, "backend_path", return_value=self.backend):
            args = cli.parser().parse_args(self.args)
            cmd = cli.command(args)
        self.assertEqual(cmd[0], self.backend)
        self.assertIn("--offline", cmd)
        self.assertIn("--single-turn", cmd)
        self.assertIn(str(self.prompt.resolve()), cmd)
        self.assertNotIn("private text", cmd)
        self.assertEqual(cmd[cmd.index("--gpu-layers") + 1], "0")

    def test_invalid_model_never_executes(self):
        self.model.write_bytes(b"bad!")
        with patch.object(cli, "backend_path", return_value=self.backend), \
             patch.object(cli.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(self.args), 2)
            run.assert_not_called()

    def test_timeout_and_exit_propagation(self):
        with patch.object(cli, "backend_path", return_value=self.backend), \
             patch.object(cli.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            run.return_value.returncode = 7
            self.assertEqual(cli.main(self.args), 7)
            self.assertFalse(run.call_args.kwargs["shell"])
            self.assertEqual(run.call_args.kwargs["timeout"], 300)
            self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
            run.side_effect = subprocess.TimeoutExpired("backend", 1)
            self.assertEqual(cli.main(self.args), 124)

    def test_environment_overrides_removed(self):
        with patch.dict(os.environ, {"LLAMA_ARG_HF_REPO": "remote/model", "HF_TOKEN": "secret",
                                     "LLAMA_ARG_SERVER_BASE": "https://example.invalid", "PATH": "test"}):
            env = cli.backend_env()
        self.assertNotIn("LLAMA_ARG_HF_REPO", env)
        self.assertNotIn("LLAMA_ARG_SERVER_BASE", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["PATH"], "test")

    def test_doctor_does_not_claim_inference(self):
        out = io.StringIO()
        with patch.object(cli, "backend_path", return_value=self.backend), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["doctor"]), 0)
        self.assertFalse(json.loads(out.getvalue())["inference_verified"])


if __name__ == "__main__":
    unittest.main()
