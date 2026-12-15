// Parity between the browser calculator (docs/fit.mjs) and zerostack/fit.py.
// Run from the repository root: node --test tests/site.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { plan, budgetFromTotal, GIB } from "../docs/fit.mjs";

const python = process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
const cases = [[12, 8192, "f16"], [48, 8192, "f16"], [16, 32768, "q8_0"], [8, 4096, "q4_0"], [0.5, 2048, "f16"]];

test("browser plan matches Python plan exactly", () => {
  const script = `
import json, sys
from zerostack import fit, hardware
cases = json.loads(sys.argv[1])
out = [fit.plan(int(g * fit.GIB), c, k) for g, c, k in cases]
out.append([hardware.reserve_bytes(t * fit.GIB) for t in (8, 16, 64)])
print(json.dumps(out))`;
  const expected = JSON.parse(execFileSync(python, ["-c", script, JSON.stringify(cases)], { encoding: "utf8" }));
  cases.forEach(([g, c, k], i) => {
    const actual = plan(Math.trunc(g * GIB), c, k);
    assert.deepEqual(actual.recommended, expected[i].recommended, `recommendation ${g} GiB`);
    assert.deepEqual(actual.rows.map((r) => [r.tier, r.quant, r.estimated_total_bytes, r.fits]),
                     expected[i].rows.map((r) => [r.tier, r.quant, r.estimated_total_bytes, r.fits]));
  });
  [8, 16, 64].forEach((t, i) => assert.equal(t * GIB - budgetFromTotal(t * GIB), expected.at(-1)[i]));
});
