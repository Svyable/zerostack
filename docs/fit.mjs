// Browser mirror of zerostack/fit.py (plan only). tests/site.test.mjs checks parity.
// Estimates, not measurements.
export const DATA = /* fit-data */ {"quants": {"Q4_K_M": 4.89, "Q5_K_M": 5.7, "Q6_K": 6.56, "Q8_0": 8.5, "F16": 16.0}, "kv_types": {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}, "tiers": [{"tier": "1B", "params": 1200000000.0, "kv_bytes_per_token_f16": 32768}, {"tier": "3B", "params": 3200000000.0, "kv_bytes_per_token_f16": 114688}, {"tier": "8B", "params": 8000000000.0, "kv_bytes_per_token_f16": 131072}, {"tier": "14B", "params": 14700000000.0, "kv_bytes_per_token_f16": 163840}, {"tier": "32B", "params": 32500000000.0, "kv_bytes_per_token_f16": 262144}, {"tier": "70B", "params": 70600000000.0, "kv_bytes_per_token_f16": 327680}]} /* end-fit-data */;
export const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

export function margin(weights) {
  return Math.max(512 * MIB, Math.floor(weights * 0.05));
}

export function estimate(weights, kvPerTokenF16, context, kvType = "f16") {
  if (!(kvType in DATA.kv_types)) throw new Error("unknown KV cache type");
  if (!Number.isInteger(context) || context < 1) throw new Error("context must be a positive integer");
  const kv = Math.floor((kvPerTokenF16 / 2) * DATA.kv_types[kvType] * context);
  const m = margin(weights);
  return { weights_bytes: Math.floor(weights), kv_cache_bytes: kv, margin_bytes: m,
           estimated_total_bytes: Math.floor(weights) + kv + m };
}

export function plan(budget, context, kvType = "f16") {
  if (!(budget > 0)) throw new Error("an inference memory budget is required");
  const rows = [];
  for (const tier of DATA.tiers) {
    for (const [quant, bits] of Object.entries(DATA.quants)) {
      const row = estimate((tier.params * bits) / 8, tier.kv_bytes_per_token_f16, context, kvType);
      rows.push({ tier: tier.tier, quant, ...row, fits: row.estimated_total_bytes <= budget });
    }
  }
  let recommended = null;
  for (const tier of [...DATA.tiers].reverse()) {
    const options = rows.filter((r) => r.tier === tier.tier && r.fits && r.quant !== "F16");
    if (options.length) {
      const best = options.reduce((a, b) => (DATA.quants[b.quant] > DATA.quants[a.quant] ? b : a));
      recommended = { tier: best.tier, quant: best.quant };
      break;
    }
  }
  return { budget_bytes: budget, context, kv_cache_type: kvType, recommended, rows };
}

/** Same reserve policy as zerostack/hardware.py: keep max(4 GiB, 25%) for the OS and apps. */
export function budgetFromTotal(totalBytes) {
  return Math.max(0, totalBytes - Math.max(4 * GIB, Math.floor(totalBytes / 4)));
}
