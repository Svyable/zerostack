"""Build a "laptop card": what this machine can do, with measured and estimated kept apart.

Measured rows come only from JSON files the operator supplies (benchmark and
evaluation output from this repository). Estimated rows come from the fit planner.
"""
import json

from zerostack.fit import GIB, plan


def gib(value):
    return "unknown" if value is None else "{:.1f} GiB".format(value / GIB)


def load_benchmark(data):
    if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("metrics"), dict):
        raise ValueError("not a ZeroStack benchmark result")
    rows = []
    for kind in ("prefill", "decode"):
        metric = data["metrics"].get(kind)
        if not isinstance(metric, dict):
            raise ValueError("benchmark result is missing " + kind)
        rows.append({"model_sha256": data.get("model_sha256"), "model_type": metric.get("model_type"),
                     "kind": kind, "tokens": metric.get("tokens"),
                     "median": metric.get("median_tokens_per_second"),
                     "minimum": metric.get("minimum_tokens_per_second"),
                     "repetitions": data.get("repetitions"), "threads": data.get("threads"),
                     "gpu_layers": data.get("gpu_layers"), "context_depth": data.get("context_depth")})
    return rows


def load_quality(data):
    quality = data.get("quality") if isinstance(data, dict) else None
    if not isinstance(quality, dict) or "passed" not in quality or "total" not in quality:
        raise ValueError("not a ZeroStack evaluation result")
    return quality


def card(hardware, context=4096, benchmarks=(), quality=None):
    lines = ["# ZeroStack laptop card", "",
             "Device profile: `{}`".format(hardware.get("device_profile")), "",
             "## Machine (detected)", "",
             "| Field | Value |", "| --- | --- |",
             "| OS | {} {} ({}) |".format(hardware.get("os"), hardware.get("os_release"), hardware.get("architecture")),
             "| CPU | {} |".format(hardware.get("cpu") or "unknown"),
             "| Cores | {} physical, {} logical |".format(hardware.get("physical_cores") or "?", hardware.get("logical_cpus") or "?"),
             "| CPU features | {} |".format(", ".join(hardware.get("cpu_features") or []) or "none detected"),
             "| Memory | {} total, {} for inference after reserve |".format(
                 gib(hardware.get("memory_total_bytes")), gib(hardware.get("inference_budget_bytes"))),
             "| GPUs | {} |".format(", ".join(g.get("name") or g.get("vendor") for g in hardware.get("gpus") or []) or "none detected"),
             ""]
    lines += ["## Measured", ""]
    rows = [row for result in benchmarks for row in load_benchmark(result)]
    if rows:
        lines += ["| Model | Phase | Tokens | Median tok/s | Min tok/s | Reps | Threads | GPU layers | Depth |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append("| {} `{}` | {} | {} | {:.1f} | {:.1f} | {} | {} | {} | {} |".format(
                r["model_type"] or "model", (r["model_sha256"] or "")[:12], r["kind"], r["tokens"],
                r["median"], r["minimum"], r["repetitions"], r["threads"], r["gpu_layers"], r["context_depth"]))
        lines.append("")
    else:
        lines += ["No measurements supplied. Run `python -m zerostack.benchmark` and pass the JSON with `--benchmark`.", ""]
    if quality is not None:
        q = load_quality(quality)
        lines += ["Development quality gate: {}/{} on `{}` (public fixtures, not held-out evidence).".format(
            q["passed"], q["total"], q.get("suite")), ""]
    budget = hardware.get("inference_budget_bytes")
    lines += ["## Estimated (not measured)", ""]
    if not budget:
        lines += ["Memory could not be read, so no sizing estimate is given.", ""]
    else:
        result = plan(budget, context)
        best = result["recommended"]
        lines += ["At {} tokens of context, the largest generic dense tier that fits is **{}**.".format(
            context, "{} at {}".format(best["tier"], best["quant"]) if best else "none"), "",
            "| Tier | Q4_K_M | Q5_K_M | Q6_K | Q8_0 | F16 |", "| --- | --- | --- | --- | --- | --- |"]
        tiers = []
        for row in result["rows"]:
            if row["tier"] not in tiers:
                tiers.append(row["tier"])
        for tier in tiers:
            cells = [("fits " if r["fits"] else "no ") + gib(r["estimated_total_bytes"])
                     for r in result["rows"] if r["tier"] == tier]
            lines.append("| {} | {} |".format(tier, " | ".join(cells)))
        lines += ["", result["caveat"], ""]
    lines += ["Inference quality, network isolation and security are not certified by this card."]
    return "\n".join(lines) + "\n"


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)
