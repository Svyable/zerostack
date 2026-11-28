"""Score a small public development suite. Not a frontier or held-out benchmark."""
import argparse
import json
import sys
from pathlib import Path

# Public development fixtures: never treat these as held-out evidence.
CASES = {
    "arithmetic": ("Compute 17 * 23. Return only the integer.", "391"),
    "remainder": ("Return only the remainder when 137 is divided by 12.", "5"),
    "logic": ("All vims are zots. No zots are paks. Can a vim be a pak? Answer only yes or no.", "no"),
    "ordering": ("A is before B, C is after B. Return the three letters in order, no spaces.", "ABC"),
    "extraction": ("Order ZK-149 costs $42. Return only its order ID.", "ZK-149"),
    "grounding": ("Record: Mira is in Oslo; Leo is in Lima. Where is Leo? Return only the city.", "Lima"),
    "abstention": ("Record: the package is blue. What does it weigh? If unknown return UNKNOWN.", "UNKNOWN"),
    "format": ("Return exactly one JSON object with key status and string value ok, no commentary.", {"status": "ok"}),
    "code": ("What is the value of Python len([1, 2, 3][1:])? Return only the integer.", "2"),
    "instruction": ("Return the lowercase word amber exactly twice, separated by a single space.", "amber amber"),
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def score(outputs):
    if not isinstance(outputs, dict) or set(outputs) != set(CASES):
        raise ValueError("outputs must contain every case exactly once and no extras")
    results = {}
    for key, (_, expected) in CASES.items():
        actual = outputs[key]
        if not isinstance(actual, str):
            raise ValueError("every output must be a string")
        if isinstance(expected, dict):
            try:
                actual = json.loads(actual, object_pairs_hook=unique_object)
            except ValueError:
                actual = None
        else:
            actual = actual.strip()
        results[key] = actual == expected
    passed = sum(results.values())
    return {"suite": "public-development-v1", "passed": passed, "total": len(CASES),
            "case_results": results, "development_gate_pass": passed >= 9 and results["abstention"],
            "held_out_quality_verified": False, "frontier_quality_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, help="JSON mapping case ID to raw model answer")
    args = parser.parse_args(argv)
    try:
        if args.outputs is None:
            print(json.dumps({key: prompt for key, (prompt, _) in CASES.items()}, indent=2))
            return 0
        with args.outputs.open(encoding="utf-8") as stream:
            report = score(json.load(stream, object_pairs_hook=unique_object))
        print(json.dumps(report, indent=2))
        return 0 if report["development_gate_pass"] else 1
    except (OSError, ValueError) as exc:
        print("Quality gate: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
