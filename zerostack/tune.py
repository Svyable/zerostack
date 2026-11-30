"""Bounded local llama-bench configuration sweep; never downloads models."""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

from zerostack.benchmark import sha256, summarize
from zerostack.cli import backend_env, backend_path, local_file, positive, integer

MAX_CONFIGS = 24


def csv_ints(value):
    try:
        values = [int(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or len(values) > MAX_CONFIGS or len(set(values)) != len(values) or min(values) < 0:
        raise argparse.ArgumentTypeError("expected unique nonnegative integers")
    return values


def rank(results, max_cv):
    if not math.isfinite(max_cv) or not 0 <= max_cv <= 1:
        raise ValueError("invalid variability limit")
    eligible = []
    for row in results:
        if "metrics" not in row:
            continue
        pp, tg = row["metrics"]["prefill"], row["metrics"]["decode"]
        if max(pp["coefficient_of_variation"], tg["coefficient_of_variation"]) <= max_cv:
            eligible.append(row)
    # Prefer the slowest observed decode sample, then median, then prefill.
    # This is a conservative heuristic, not a statistical confidence bound.
    eligible.sort(key=lambda row: (
        -row["metrics"]["decode"]["minimum_tokens_per_second"],
        -row["metrics"]["decode"]["median_tokens_per_second"],
        -row["metrics"]["prefill"]["median_tokens_per_second"],
        row["gpu_layers"], row["threads"],
    ))
    return eligible


def sweep(executable, model, threads, layers, prompt, generation, depth,
          repeats, timeout, max_cv, budget_seconds):
    if (not threads or not layers or len(threads)*len(layers) > MAX_CONFIGS
            or min(threads) < 1 or min(layers) < 0 or repeats < 3
            or budget_seconds < 1 or not math.isfinite(max_cv) or not 0 <= max_cv <= 1):
        raise ValueError("invalid or oversized tuning sweep")
    model_sha, bench_sha = sha256(model), sha256(executable)
    deadline = time.monotonic() + budget_seconds
    results = []
    for thread in threads:
        for layer in layers:
            row = {"threads": thread, "gpu_layers": layer}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                row["error"] = "total budget exhausted"
            else:
                command = [executable, "-m", str(model), "-p", str(prompt), "-n", str(generation),
                           "-d", str(depth), "-t", str(thread), "-ngl", str(layer),
                           "-r", str(repeats), "-o", "json"]
                try:
                    proc = subprocess.run(command, shell=False, stdin=subprocess.DEVNULL,
                                          capture_output=True, env=backend_env(),
                                          timeout=min(timeout, remaining), check=False)
                    if proc.returncode:
                        raise ValueError("benchmark exited with status " + str(proc.returncode))
                    row["metrics"] = summarize(json.loads(proc.stdout), prompt, generation,
                                               repeats, thread, layer, depth)
                except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    # Avoid logging subprocess command lines and private paths.
                    row["error"] = type(exc).__name__
            results.append(row)
    eligible = rank(results, max_cv)
    return {"schema": 1, "os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(), "logical_cpus": os.cpu_count(),
            "model_sha256": model_sha, "bench_sha256": bench_sha,
            "prompt_tokens": prompt, "generation_tokens": generation,
            "context_depth": depth, "repetitions": repeats, "max_cv": max_cv,
            "complete_sweep": all("metrics" in row for row in results),
            "recommended_benchmark_configuration": (
                {"threads": eligible[0]["threads"], "gpu_layers": eligible[0]["gpu_layers"]}
                if eligible and all("metrics" in row for row in results) else None),
            "eligible_count": len(eligible), "results": results,
            "quality_verified": False, "memory_budget_verified": False,
            "application_speedup_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=csv_ints, required=True)
    parser.add_argument("--gpu-layers", type=csv_ints, default=[0])
    parser.add_argument("--prompt-tokens", type=positive, default=512)
    parser.add_argument("--generation-tokens", type=positive, default=128)
    parser.add_argument("--context-depth", type=integer, default=0)
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--budget-seconds", type=positive, default=600)
    parser.add_argument("--max-cv", type=float, default=.15)
    args = parser.parse_args(argv)
    try:
        executable = backend_path(args.bench)
        model = local_file(args.model)
        with model.open("rb") as stream:
            if model.suffix.lower() != ".gguf" or stream.read(4) != b"GGUF":
                raise ValueError("expected a local GGUF model")
        report = sweep(executable, model, args.threads, args.gpu_layers, args.prompt_tokens,
                       args.generation_tokens, args.context_depth, args.repeats, args.timeout,
                       args.max_cv, args.budget_seconds)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["recommended_benchmark_configuration"] else 1
    except (OSError, ValueError) as exc:
        print("Tuning failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
