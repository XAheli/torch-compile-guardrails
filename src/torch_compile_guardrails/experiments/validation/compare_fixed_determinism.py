#!/usr/bin/env python3
"""Compare two completed fixed-prefix runs without exporting predictions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selection_path = args.run / "private-selection.json"
    selection = json.loads(selection_path.read_text())
    cases = selection["cases"]
    results = {}
    for mode in ("default", "strict"):
        root = args.run / mode
        summary = json.loads((root / "summary.json").read_text())
        rows = json.loads((root / "private-records.json").read_text())["records"]
        records = {(row["prompt_index"], row["repeat"]): row for row in rows}
        expected = {(case["prompt_index"], n) for case in cases for n in range(5)}
        if (
            summary["mode"] != mode
            or summary["selection_sha256"] != sha(selection_path)
            or len(records) != len(rows)
            or set(records) != expected
        ):
            raise ValueError("fixed-prefix result identity or coverage differs")
        results[mode] = {
            "summary": summary,
            "records": records,
            "summary_sha256": sha(root / "summary.json"),
            "records_sha256": sha(root / "private-records.json"),
        }
    positions = Counter()
    affected = set()
    observations = 0
    for key, default in results["default"]["records"].items():
        strict = results["strict"]["records"][key]
        if len(default["argmax"]) != len(strict["argmax"]):
            raise ValueError("prediction lengths differ")
        for position, (a, b) in enumerate(zip(default["argmax"], strict["argmax"], strict=True)):
            observations += 1
            if a != b:
                positions[str(position)] += 1
                affected.add(key[0])
    report = {
        "selection_sha256": sha(selection_path),
        "prompts": len(cases),
        "repetitions_per_prompt": 5,
        "paired_prediction_observations": observations,
        "default_vs_strict_argmax_disagreements": sum(positions.values()),
        "prompts_with_any_cross_setting_disagreement": len(affected),
        "disagreements_by_position": dict(positions),
        "conditions": {mode: value["summary"] for mode, value in results.items()},
        "input_sha256": {
            mode: {"summary": value["summary_sha256"], "records": value["records_sha256"]}
            for mode, value in results.items()
        },
        "limitations": [
            "Post-hoc selected fixed-token fixture; cross-process results do not prove a causal root cause.",
            "Extra top-two observations alter the original generation path; no latency or safety claim.",
            "Deterministic Torch mode does not guarantee determinism of all compiled or custom kernels.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
