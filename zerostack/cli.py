"""Minimal, explicit local inference adapter for llama.cpp."""
import argparse
import http.client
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


def backend_path(value=None, name="llama-cli"):
    candidate = value or shutil.which(name)
    if not candidate:
        raise ValueError(name + " not found; install a trusted local build or specify --backend")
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

    hardware = commands.add_parser("hardware", help="describe this machine (no subprocess, no network)")
    hardware.add_argument("--json", action="store_true", help="print the raw JSON profile")

    fit = commands.add_parser("fit", help="estimate whether a local GGUF fits in memory")
    fit.add_argument("--model", required=True)
    fit.add_argument("--context", type=positive, default=4096)
    fit.add_argument("--kv-cache", choices=["f16", "q8_0", "q4_0"], default="f16")
    fit.add_argument("--memory-gib", type=float, help="override the detected inference budget")

    plan = commands.add_parser("plan", help="which model sizes could this machine run?")
    plan.add_argument("--context", type=positive, default=4096)
    plan.add_argument("--kv-cache", choices=["f16", "q8_0", "q4_0"], default="f16")
    plan.add_argument("--memory-gib", type=float, help="override the detected inference budget")

    index = commands.add_parser("index", help="index a folder for local retrieval")
    index.add_argument("--root", required=True)
    index.add_argument("--out", required=True, help="index file to write (contains copies of the text)")

    search = commands.add_parser("search", help="search a folder or saved index")
    source = search.add_mutually_exclusive_group(required=True)
    source.add_argument("--root")
    source.add_argument("--index")
    search.add_argument("--k", type=positive, default=5)
    search.add_argument("query")

    ask = commands.add_parser("ask", help="answer a question with a local model and permitted tools")
    ask.add_argument("--backend", help="trusted local llama-server executable")
    ask.add_argument("--model", required=True)
    knowledge = ask.add_mutually_exclusive_group()
    knowledge.add_argument("--root", help="folder the model may search (read-only)")
    knowledge.add_argument("--index", help="saved index the model may search")
    ask.add_argument("--tools", default=None,
                     help="comma list from search,read,calculate (default: all that apply)")
    ask.add_argument("--max-steps", type=positive, default=6)
    ask.add_argument("--context", type=positive, default=8192)
    ask.add_argument("--gpu-layers", type=integer, default=0)
    ask.add_argument("--tokens", type=positive, default=512)
    ask.add_argument("--timeout", type=positive, default=300)
    ask.add_argument("question")

    card = commands.add_parser("card", help="write a Markdown laptop card (measured vs estimated)")
    card.add_argument("--benchmark", action="append", default=[], help="benchmark JSON (repeatable)")
    card.add_argument("--quality", help="evaluation JSON from zerostack.session --evaluate")
    card.add_argument("--context", type=positive, default=4096)
    return result


def budget_from(args, info):
    if args.memory_gib is not None:
        if not args.memory_gib > 0:
            raise ValueError("--memory-gib must be positive")
        return int(args.memory_gib * 1024 ** 3)
    return info["inference_budget_bytes"]


def load_index(args):
    from zerostack.retrieval import Index
    if getattr(args, "index", None):
        return Index.load(args.index)
    if getattr(args, "root", None):
        return Index.build(args.root)
    return None


def extended(args):
    from zerostack import fit, hardware, report
    if args.action == "hardware":
        info = hardware.detect()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(report.card(info).split("## Measured")[0].rstrip())
        return 0
    if args.action in ("fit", "plan"):
        info = hardware.detect() if args.memory_gib is None else {}
        budget = budget_from(args, info)
        if args.action == "fit":
            result = fit.fit_file(local_file(args.model), budget, args.context, args.kv_cache)
            print(json.dumps(result, indent=2))
            return 0 if result["fits"] else 1
        print(json.dumps(fit.plan(budget, args.context, args.kv_cache), indent=2))
        return 0
    if args.action == "index":
        index = load_index(args)
        index.save(args.out)
        print(json.dumps(index.stats(), indent=2))
        return 0
    if args.action == "search":
        index = load_index(args)
        print(json.dumps(index.search(args.query, args.k), indent=2, ensure_ascii=False))
        return 0
    if args.action == "card":
        benchmarks = [report.read_json(path) for path in args.benchmark]
        quality = report.read_json(args.quality) if args.quality else None
        sys.stdout.write(report.card(hardware.detect(), args.context, benchmarks, quality))
        return 0
    if args.action == "ask":
        from zerostack.agent import Agent
        from zerostack.session import Session
        index = load_index(args)
        if args.tools is None:
            tools = ("search", "read", "calculate") if index else ("calculate",)
        else:
            tools = tuple(t.strip() for t in args.tools.split(",") if t.strip())
        backend = backend_path(args.backend, "llama-server")
        with Session(backend, args.model, args.context, args.gpu_layers, args.timeout) as session:
            agent = Agent(lambda messages, schema: session.chat(messages, args.tokens, schema)["answer"],
                          index, tools, args.max_steps)
            result = agent.run(args.question)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["stopped"] == "answered" else 1
    raise ValueError("unknown command")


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
        if args.action != "run":
            return extended(args)
        result = subprocess.run(command(args), shell=False, stdin=subprocess.DEVNULL,
                                env=backend_env(), timeout=args.timeout, check=False)
        return result.returncode if result.returncode >= 0 else 1
    except subprocess.TimeoutExpired:
        print("ZeroStack: inference timed out", file=sys.stderr)
        return 124
    except (OSError, ValueError, SyntaxError, http.client.HTTPException) as exc:
        print("ZeroStack: " + str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
