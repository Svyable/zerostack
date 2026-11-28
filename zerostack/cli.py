"""Minimal, explicit local inference adapter for llama.cpp."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def integer(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def positive(value):
    result = integer(value)
    if result == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def backend_path(value=None):
    candidate = value or shutil.which("llama-cli")
    if not candidate:
        raise ValueError("llama-cli not found; install a trusted local build or specify --backend")
    path = Path(candidate).resolve(strict=True)
    if not path.is_file() or (os.name == "nt" and path.suffix.lower() != ".exe"):
        raise ValueError("backend must be a local executable file (EXE on Windows)")
    if not os.access(path, os.X_OK):
        raise ValueError("backend is not executable")
    return str(path)


def local_file(value):
    path = Path(value).resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected a regular file: " + str(path))
    return path


def command(args):
    exe = backend_path(args.backend)
    model = local_file(args.model)
    if model.suffix.lower() != ".gguf":
        raise ValueError("model must be a GGUF file")
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("model is missing the GGUF magic header")
    prompt = local_file(args.prompt_file)
    return [
        exe, "--offline", "--single-turn", "--simple-io",
        "--no-display-prompt", "--no-escape",
        "--model", str(model), "--file", str(prompt),
        "--n-predict", str(args.tokens), "--ctx-size", str(args.context),
        "--gpu-layers", str(args.gpu_layers),
    ]


def backend_env():
    # Keep OS and dynamic-library configuration, but remove inherited runtime
    # argument overrides and Hugging Face credentials.
    return {k: v for k, v in os.environ.items()
            if not k.upper().startswith("LLAMA_ARG_")
            and k.upper() not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}


def parser():
    result = argparse.ArgumentParser(prog="zerostack")
    commands = result.add_subparsers(dest="action", required=True)
    doctor = commands.add_parser("doctor", help="report host and backend discovery")
    doctor.add_argument("--backend")
    run = commands.add_parser("run", help="run one local prompt")
    run.add_argument("--backend")
    run.add_argument("--model", required=True)
    run.add_argument("--prompt-file", required=True)
    run.add_argument("--tokens", type=positive, default=256)
    run.add_argument("--context", type=positive, default=2048)
    run.add_argument("--gpu-layers", type=integer, default=0)
    run.add_argument("--timeout", type=positive, default=300)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action == "doctor":
            try:
                backend = backend_path(args.backend)
                error = None
            except (OSError, ValueError) as exc:
                backend, error = None, str(exc)
            print(json.dumps({"os": platform.system(), "arch": platform.machine(),
                              "python": platform.python_version(),
                              "backend": backend, "backend_error": error,
                              "inference_verified": False}, indent=2))
            return 0 if backend else 1
        result = subprocess.run(command(args), shell=False, stdin=subprocess.DEVNULL,
                                env=backend_env(), timeout=args.timeout, check=False)
        return result.returncode if result.returncode >= 0 else 1
    except subprocess.TimeoutExpired:
        print("ZeroStack: inference timed out", file=sys.stderr)
        return 124
    except (OSError, ValueError) as exc:
        print("ZeroStack: " + str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
