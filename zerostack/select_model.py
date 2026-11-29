"""Select a candidate from local, explicitly supplied evaluation evidence.

This is a policy engine, not hardware detection or an attestation system.
No network, no downloads, no model execution.
"""
import argparse
import json
import math
from pathlib import Path
import sys

from zerostack.quality import unique_object

GIB = 1024 ** 3


def number(value, label, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError("invalid " + label)
    return value


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid SHA-256")
    return value


def nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid " + label)
    return value


def select(candidates, budget_bytes, profile, suite, context, floor=0.9):
    number(budget_bytes, "memory budget", 1)
    number(floor, "quality floor")
    if floor > 1 or not isinstance(candidates, list) or not candidates:
        raise ValueError("expected candidates and quality floor in [0, 1]")
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    nonempty(profile, "device profile")
    nonempty(suite, "evaluation suite")
    accepted, rejected, seen = [], [], set()
    for row in candidates:
        if not isinstance(row, dict):
            raise ValueError("candidate must be an object")
        name = nonempty(row.get("id"), "candidate ID")
        if name in seen:
            raise ValueError("duplicate candidate ID: " + name)
        seen.add(name)
        model = digest(row.get("model_sha256"))
        runtime = digest(row.get("runtime_sha256"))
        configuration = digest(row.get("configuration_sha256"))
        nonempty(row.get("license"), "model license")
        if not isinstance(row.get("quality"), dict) or not isinstance(row.get("performance"), dict):
            raise ValueError("missing evidence object")
        q, p = row["quality"], row["performance"]
        for evidence in (q, p):
            if (digest(evidence.get("model_sha256")), digest(evidence.get("runtime_sha256")),
                    digest(evidence.get("configuration_sha256"))) != (model, runtime, configuration):
                raise ValueError("evidence identity mismatch: " + name)
        score = number(q.get("accuracy"), "accuracy")
        if score > 1:
            raise ValueError("accuracy exceeds one")
        peak = number(p.get("peak_memory_bytes"), "peak memory", 1)
        speed = number(p.get("median_decode_tps"), "median decode speed", 0.000001)
        low = number(p.get("minimum_decode_tps"), "minimum decode speed", 0.000001)
        if low > speed:
            raise ValueError("minimum decode exceeds median")
        reasons = []
        if q.get("suite") != suite:
            reasons.append("different evaluation suite")
        if q.get("complete") is not True or q.get("critical_pass") is not True:
            reasons.append("incomplete evaluation or failed critical gate")
        if score < floor:
            reasons.append("below quality floor")
        if p.get("device_profile") != profile or p.get("context_tokens") != context:
            reasons.append("different device or context")
        if type(p.get("repetitions")) is not int or p["repetitions"] < 3:
            reasons.append("insufficient repeated measurements")
        if peak > budget_bytes:
            reasons.append("measured peak memory exceeds budget")
        if row.get("license_reviewed") is not True:
            reasons.append("license not reviewed")
        if reasons:
            rejected.append({"id": name, "reasons": reasons})
        else:
            accepted.append({"id": name, "accuracy": score, "median_decode_tps": speed,
                             "minimum_decode_tps": low, "peak_memory_bytes": peak})
    # Prefer stronger quality first; use sustained speed as the tie breaker.
    accepted.sort(key=lambda x: (-x["accuracy"], -x["minimum_decode_tps"],
                                 -x["median_decode_tps"], x["peak_memory_bytes"], x["id"]))
    return {"selected": accepted[0]["id"] if accepted else None,
            "eligible": accepted, "rejected": rejected,
            "policy": "quality-first-v1", "evidence_independently_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--budget-gib", type=float, required=True,
                        help="available inference memory after OS and application reserve")
    parser.add_argument("--device-profile", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--quality-floor", type=float, default=0.9)
    args = parser.parse_args(argv)
    try:
        with args.evidence.open(encoding="utf-8") as stream:
            rows = json.load(stream, object_pairs_hook=unique_object)
        result = select(rows, args.budget_gib * GIB, args.device_profile,
                        args.suite, args.context, args.quality_floor)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["selected"] else 1
    except (OSError, ValueError) as exc:
        print("Model selection: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
