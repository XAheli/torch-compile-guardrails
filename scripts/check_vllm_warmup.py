#!/usr/bin/env python
"""Check warmup outcomes and coverage of registered workload groups."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def prompt_group(length):
    if length <= 512:
        return "1-512"
    if length <= 2048:
        return "513-2048"
    if length <= 8192:
        return "2049-8192"
    return "8193+"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-duration", type=float, default=120)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.minimum_duration <= 0:
        parser.error("minimum duration must be positive")
    raw = args.workload.read_bytes()
    workload = [json.loads(line) for line in raw.splitlines() if line]
    summary = json.loads((args.warmup / "summary.json").read_text())
    rows = [json.loads(line) for line in (args.warmup / "requests.jsonl").read_text().splitlines()]
    errors = []
    if (
        not workload
        or any(not row["prompt_token_ids"] or row["max_tokens"] <= 0 for row in workload)
        or hashlib.sha256(raw).hexdigest() != summary["workload_sha256"]
    ):
        errors.append("workload missing or hash mismatch")
    if (
        summary["measurement_seconds"] < args.minimum_duration
        or len(rows) != summary["scheduled_requests"]
        or len(rows) != summary["recorded_requests"]
        or [row["index"] for row in rows] != list(range(len(rows)))
        or dict(Counter(row["outcome"] for row in rows)) != summary["outcomes"]
    ):
        errors.append("warmup duration or request records are inconsistent")
    allowed = {"length", "stop", "eos", "stop_string"}
    successful = [
        row for row in rows if row["outcome"] in allowed and row["first_text_ms"] is not None
    ]
    if len(successful) != len(rows):
        errors.append("warmup contains errors, blocks, or requests without visible text")
    expected_groups = {prompt_group(len(row["prompt_token_ids"])) for row in workload}
    expected_outputs = {row["max_tokens"] for row in workload}
    actual_groups = Counter(prompt_group(row["prompt_tokens"]) for row in successful)
    actual_outputs = Counter(row["max_tokens"] for row in successful)
    if expected_groups - actual_groups.keys():
        errors.append("prompt-length groups are missing")
    if expected_outputs - actual_outputs.keys():
        errors.append("output limits are missing")
    report = {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "measurement_seconds": summary["measurement_seconds"],
        "requests": len(rows),
        "outcomes": summary["outcomes"],
        "expected_prompt_groups": sorted(expected_groups),
        "observed_prompt_groups": dict(actual_groups),
        "expected_output_limits": sorted(expected_outputs),
        "observed_output_limits": dict(actual_outputs),
        "note": "Group coverage does not establish CUDA-graph coverage for every shape.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
