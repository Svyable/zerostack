"""Estimate whether a model fits in memory, before downloading or loading it.

Two modes:
- fit_file: exact weight bytes from a local GGUF plus a KV-cache estimate from its
  own declared attention shape.
- plan: generic dense-model tiers with an assumed typical attention shape, for
  "what could this laptop run?" questions with no file in hand.

Everything here is an estimate labeled as such. Measured peak memory from a real
run (see benchmark and select_model) always outranks it.
"""
from pathlib import Path

from zerostack.gguf import architecture, read_metadata

GIB = 1024 ** 3
MIB = 1024 ** 2

# Approximate average bits per weight of common llama.cpp GGUF quantizations.
QUANTS = {"Q4_K_M": 4.89, "Q5_K_M": 5.70, "Q6_K": 6.56, "Q8_0": 8.50, "F16": 16.0}
# KV-cache element size in bytes for llama.cpp --cache-type-k/v.
KV_TYPES = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}

# Generic dense tiers. KV bytes/token assume a typical grouped-query attention
# layout (8 KV heads, f16) for that size; they are not any specific model.
TIERS = [
    {"tier": "1B", "params": 1.2e9, "kv_bytes_per_token_f16": 32 * 1024},
    {"tier": "3B", "params": 3.2e9, "kv_bytes_per_token_f16": 112 * 1024},
    {"tier": "8B", "params": 8.0e9, "kv_bytes_per_token_f16": 128 * 1024},
    {"tier": "14B", "params": 14.7e9, "kv_bytes_per_token_f16": 160 * 1024},
    {"tier": "32B", "params": 32.5e9, "kv_bytes_per_token_f16": 256 * 1024},
    {"tier": "70B", "params": 70.6e9, "kv_bytes_per_token_f16": 320 * 1024},
]


def margin(weights):
    """Heuristic headroom for compute buffers and runtime state."""
    return max(512 * MIB, int(weights * 0.05))


def estimate(weights, kv_per_token_f16, context, kv_type="f16"):
    if kv_type not in KV_TYPES:
        raise ValueError("unknown KV cache type")
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    kv = None if kv_per_token_f16 is None else int(kv_per_token_f16 / 2 * KV_TYPES[kv_type] * context)
    total = None if kv is None else int(weights) + kv + margin(weights)
    return {"weights_bytes": int(weights), "kv_cache_bytes": kv,
            "margin_bytes": margin(weights), "estimated_total_bytes": total}


def fit_file(path, budget, context, kv_type="f16"):
    path = Path(path)
    version, tensors, metadata = read_metadata(path)
    info = architecture(metadata)
    result = estimate(path.stat().st_size, info["kv_bytes_per_token_f16"], context, kv_type)
    total = result["estimated_total_bytes"]
    trained = info.get("training_context")
    notes = []
    if total is None:
        notes.append("no standard attention shape declared; KV cache not estimated")
    if isinstance(trained, int) and context > trained:
        notes.append("requested context exceeds the model's declared training context")
    return {"model": path.name, "gguf_version": version, "tensors": tensors, **info,
            "context": context, "kv_cache_type": kv_type, **result,
            "budget_bytes": budget,
            "fits": None if total is None or budget is None else total <= budget,
            "notes": notes, "estimate": True, "measured": False}


def plan(budget, context, kv_type="f16"):
    if budget is None or budget <= 0:
        raise ValueError("an inference memory budget is required")
    rows = []
    for tier in TIERS:
        for quant, bits in QUANTS.items():
            row = estimate(tier["params"] * bits / 8, tier["kv_bytes_per_token_f16"], context, kv_type)
            rows.append({"tier": tier["tier"], "quant": quant, **row,
                         "fits": row["estimated_total_bytes"] <= budget})
    # Quality-first heuristic: the largest tier that fits at 4-bit or better, then
    # the highest-precision quantization (up to Q8_0) of that tier that still fits.
    best = None
    for tier in reversed(TIERS):
        # F16 is listed for reference but never recommended: it doubles memory over
        # Q8_0 for little practical gain in local use.
        options = [r for r in rows if r["tier"] == tier["tier"] and r["fits"] and r["quant"] != "F16"]
        if options:
            best = max(options, key=lambda r: QUANTS[r["quant"]])
            break
    return {"budget_bytes": budget, "context": context, "kv_cache_type": kv_type,
            "recommended": None if best is None else {"tier": best["tier"], "quant": best["quant"]},
            "rows": rows, "policy": "largest-tier-that-fits-v1",
            "estimate": True, "measured": False,
            "caveat": "Heuristic sizing only. Verify quality with zerostack.quality and memory with a real run."}
