"""Opt-in qualification of a trusted local backend and GGUF model.

Run from the repository root: python tools/qualify.py --help.
Never downloads files or claims network isolation or model quality.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def sha256(value):
    value = value.lower()
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise argparse.ArgumentTypeError("expected a SHA-256 hex digest")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--backend-sha256", type=sha256, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", type=sha256, required=True)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--diagnostics-dir", type=Path, help="opt-in raw output for the fixed synthetic prompt only")
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("timeout must be positive")
    try:
        backend = args.backend.resolve(strict=True)
        model = args.model.resolve(strict=True)
        if digest(backend) != args.backend_sha256 or digest(model) != args.model_sha256:
            parser.error("artifact digest mismatch; no inference attempted")
        report = {
            "schema": 1, "os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(), "python": platform.python_version(),
            "backend_sha256": args.backend_sha256, "model_sha256": args.model_sha256,
            "model_bytes": model.stat().st_size,
            "context": 512, "max_generated_tokens": 16, "gpu_layers": 0,
            "network_isolation_verified": False, "generation_verified": False,
        }
        with tempfile.TemporaryDirectory(prefix="zerostack-qualification-") as directory:
            prompt = Path(directory) / "synthetic prompt.txt"
            prompt.write_text("Once upon a time, there was a little bird.", encoding="utf-8")
            start = time.monotonic()
            try:
                result = subprocess.run([
                    sys.executable, "-m", "zerostack", "run",
                    "--backend", str(backend), "--model", str(model),
                    "--prompt-file", str(prompt), "--tokens", "16",
                    "--context", "512", "--gpu-layers", "0", "--timeout", str(args.timeout),
                ], cwd=Path(__file__).resolve().parents[1], capture_output=True,
                    timeout=args.timeout + 10, check=False)
                if args.diagnostics_dir is not None:
                    args.diagnostics_dir.mkdir(parents=True, exist_ok=True)
                    (args.diagnostics_dir / "synthetic-stdout.log").write_bytes(result.stdout)
                    (args.diagnostics_dir / "synthetic-stderr.log").write_bytes(result.stderr)
                report.update(exit_code=result.returncode,
                              stdout_bytes=len(result.stdout),
                              stderr_bytes=len(result.stderr),
                              process_smoke_pass=(result.returncode == 0 and bool(result.stdout.strip())))
            except subprocess.TimeoutExpired as exc:
                if args.diagnostics_dir is not None:
                    args.diagnostics_dir.mkdir(parents=True, exist_ok=True)
                    (args.diagnostics_dir / "synthetic-stdout.log").write_bytes(exc.stdout or b"")
                    (args.diagnostics_dir / "synthetic-stderr.log").write_bytes(exc.stderr or b"")
                report.update(exit_code=124, process_smoke_pass=False)
            report["elapsed_seconds"] = round(time.monotonic() - start, 3)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["process_smoke_pass"] else 1
    except OSError as exc:
        print("Qualification error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
