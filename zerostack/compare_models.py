"""Offline paired development comparison; never promotes candidates to release evidence."""
import argparse
import http.client
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from zerostack.benchmark import sha256
from zerostack.cli import backend_path, local_file, positive, integer
from zerostack.quality import CASES, score, unique_object
from zerostack.session import Session


def verified_file(path, expected, backend=False):
    if not isinstance(path, str) or not path:
        raise ValueError("expected an explicit artifact path")
    if not isinstance(expected, str) or len(expected) != 64 or any(
        c not in "0123456789abcdef" for c in expected
    ):
        raise ValueError("expected lowercase SHA-256")
    file = Path(backend_path(path)) if backend else local_file(path)
    if sha256(file) != expected:
        raise ValueError("artifact SHA-256 mismatch")
    if not backend:
        with file.open("rb") as stream:
            if file.suffix.lower() != ".gguf" or stream.read(4) != b"GGUF":
                raise ValueError("expected local GGUF model")
    return file


def prepare(rows):
    if not isinstance(rows, list) or not 2 <= len(rows) <= 8:
        raise ValueError("expected 2–8 candidate objects")
    candidates, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("candidate must be an object")
        name = row.get("id")
        if not isinstance(name, str) or not name.strip() or len(name) > 100 or name in seen:
            raise ValueError("invalid or duplicate candidate ID")
        seen.add(name)
        layers = row.get("gpu_layers", 0)
        if type(layers) is not int or layers < 0:
            raise ValueError("gpu_layers must be a nonnegative integer")
        for field in ("model_revision", "backend_revision", "license"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("missing declared provenance: " + field)
        backend = verified_file(row.get("backend"), row.get("backend_sha256"), backend=True)
        model = verified_file(row.get("model"), row.get("model_sha256"))
        candidates.append({
            "id": name, "backend": str(backend), "model": str(model),
            "backend_sha256": row["backend_sha256"], "model_sha256": row["model_sha256"],
            "model_revision": row["model_revision"], "backend_revision": row["backend_revision"],
            "license": row["license"], "gpu_layers": layers, "model_bytes": model.stat().st_size,
        })
    return candidates


def run_trial(candidate, context, tokens, timeout, session_factory=Session):
    start = time.monotonic()
    outputs, cases = {}, {}
    with session_factory(candidate["backend"], candidate["model"], context,
                         candidate["gpu_layers"], timeout) as session:
        startup = time.monotonic() - start
        for name, (prompt, _) in CASES.items():
            before = time.monotonic()
            result = session.generate(prompt, tokens)
            elapsed = time.monotonic() - before
            outputs[name] = result["answer"]
            cases[name] = {"wall_seconds": elapsed,
                           "completion_tokens": result["completion_tokens"],
                           "finish_reason": result["finish_reason"]}
    quality = score(outputs)
    for name, case in cases.items():
        case["correct"] = quality["case_results"][name]
    return {"startup_seconds": startup, "quality": quality, "cases": cases}


def compare(candidates, context=4096, tokens=128, repeats=3, timeout=120,
            session_factory=Session):
    if type(repeats) is not int or not 3 <= repeats <= 10:
        raise ValueError("repeats must be 3–10")
    if type(context) is not int or type(tokens) is not int or not 0 < tokens < context:
        raise ValueError("invalid context or output limit")
    if type(timeout) is not int or timeout < 1:
        raise ValueError("timeout must be positive")
    trials = {c["id"]: [] for c in candidates}
    order = []
    # Alternate order to reduce systematic first/last candidate bias.
    for index in range(repeats):
        ordered = candidates if index % 2 == 0 else list(reversed(candidates))
        order.append([c["id"] for c in ordered])
        for c in ordered:
            trials[c["id"]].append(run_trial(c, context, tokens, timeout, session_factory))
    results = []
    for c in candidates:
        runs = trials[c["id"]]
        results.append({
            **{k: v for k, v in c.items() if k not in ("model", "backend")},
            "trials": runs,
            "development_gate_pass_all_trials": all(
                t["quality"]["development_gate_pass"] for t in runs),
            "minimum_correct": min(t["quality"]["passed"] for t in runs),
            "median_suite_wall_seconds": statistics.median(
                sum(case["wall_seconds"] for case in t["cases"].values()) for t in runs),
            "median_startup_seconds": statistics.median(t["startup_seconds"] for t in runs),
        })
    return {"schema": 1, "suite": "public-development-v1",
            "host": {"os": platform.system(), "release": platform.release(),
                     "architecture": platform.machine()},
            "context_tokens": context, "max_completion_tokens": tokens, "repeats": repeats,
            "temperature": 0, "seed": 42, "order": order, "candidates": results,
            "held_out_quality_verified": False, "peak_memory_measured": False,
            "network_isolation_verified": False, "provenance_independently_verified": False,
            "release_qualification": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--context", type=positive, default=4096)
    parser.add_argument("--tokens", type=positive, default=128)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--timeout", type=positive, default=120)
    args = parser.parse_args(argv)
    try:
        with args.manifest.open(encoding="utf-8") as stream:
            candidates = prepare(json.load(stream, object_pairs_hook=unique_object))
        report = compare(candidates, args.context, args.tokens, args.repeats, args.timeout)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, http.client.HTTPException, subprocess.TimeoutExpired) as exc:
        print("Comparison failed: " + str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
