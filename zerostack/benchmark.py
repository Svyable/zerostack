"""Repeatable, local llama-bench measurements (no model downloading)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

from zerostack.cli import backend_env, backend_path, local_file, positive, integer


def sha256(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def summarize(rows, prompt, generation, repeats, threads, layers, depth):
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("expected exactly two benchmark workloads")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid benchmark row")
        workload = (row.get("n_prompt"), row.get("n_gen"))
        kind = {(prompt, 0): "prefill", (0, generation): "decode"}.get(workload)
        if kind is None or kind in result:
            raise ValueError("unexpected or duplicate benchmark workload")
        for key, expected in (("n_threads", threads), ("n_gpu_layers", layers), ("n_depth", depth)):
            if row.get(key) != expected:
                raise ValueError("benchmark configuration mismatch: " + key)
        samples = row.get("samples_ts")
        if not isinstance(samples, list) or len(samples) != repeats or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in samples
        ):
            raise ValueError("invalid or incomplete throughput samples")
        mean = statistics.mean(samples)
        result[kind] = {
            "tokens": workload[0] or workload[1],
            "median_tokens_per_second": statistics.median(samples),
            "minimum_tokens_per_second": min(samples),
            "mean_tokens_per_second": mean,
            "sample_stddev_tokens_per_second": statistics.stdev(samples),
            "coefficient_of_variation": statistics.stdev(samples) / mean,
            "samples_tokens_per_second": samples,
            "cpu": row.get("cpu_info"), "gpu": row.get("gpu_info"),
            "backend": row.get("backends"), "build_commit": row.get("build_commit"),
            "model_type": row.get("model_type"),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=positive, required=True)
    parser.add_argument("--gpu-layers", type=integer, default=0)
    parser.add_argument("--prompt-tokens", type=positive, default=512)
    parser.add_argument("--generation-tokens", type=positive, default=128)
    parser.add_argument("--context-depth", type=integer, default=0)
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--timeout", type=positive, default=600)
    args = parser.parse_args(argv)
    if args.repeats < 3:
        parser.error("at least three repetitions are required")
    try:
        executable = backend_path(args.bench)
        model = local_file(args.model)
        with model.open("rb") as stream:
            if model.suffix.lower() != ".gguf" or stream.read(4) != b"GGUF":
                raise ValueError("expected local GGUF model")
        model_sha = sha256(model)
        bench_sha = sha256(executable)
        command = [executable, "-m", str(model), "-p", str(args.prompt_tokens),
                   "-n", str(args.generation_tokens), "-d", str(args.context_depth),
                   "-t", str(args.threads), "-ngl", str(args.gpu_layers),
                   "-r", str(args.repeats), "-o", "json"]
        completed = subprocess.run(command, shell=False, stdin=subprocess.DEVNULL,
                                   capture_output=True, env=backend_env(),
                                   timeout=args.timeout, check=False)
        if completed.returncode != 0:
            raise ValueError("benchmark exited with status " + str(completed.returncode))
        metrics = summarize(json.loads(completed.stdout), args.prompt_tokens,
                            args.generation_tokens, args.repeats, args.threads,
                            args.gpu_layers, args.context_depth)
        print(json.dumps({
            "schema": 1, "os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(), "logical_cpus": os.cpu_count(),
            "bench_sha256": bench_sha, "model_sha256": model_sha,
            "model_bytes": model.stat().st_size, "threads": args.threads,
            "gpu_layers": args.gpu_layers, "context_depth": args.context_depth,
            "repetitions": args.repeats, "metrics": metrics,
            "quality_verified": False, "network_isolation_verified": False,
        }, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print("Benchmark failed: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
