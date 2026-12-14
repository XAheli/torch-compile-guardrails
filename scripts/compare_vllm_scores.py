#!/usr/bin/env python
"""Compare score packets on identical forced-token engine trajectories."""

import argparse
import json
import math
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-error", type=float)
    parser.add_argument("--max-flips", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    left = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    right = [json.loads(line) for line in args.candidate.read_text().splitlines()]
    if len(left) != len(right) or not left:
        raise ValueError("record counts differ")
    errors = []
    flips = 0
    for a, b in zip(left, right, strict=True):
        if (
            a["status"] != "ok"
            or b["status"] != "ok"
            or a["prompt_ids"] != b["prompt_ids"]
            or a["token_ids"] != b["token_ids"]
            or len(a["packets"]) != len(b["packets"])
        ):
            raise ValueError("request or forced trajectory differs")
        for first, second in zip(a["packets"], b["packets"], strict=True):
            if first[:2] != second[:2]:
                raise ValueError("score position or token differs")
            if not math.isfinite(first[2]) or not math.isfinite(second[2]):
                raise ValueError("nonfinite score")
            errors.append(abs(first[2] - second[2]))
            flips += (first[2] >= args.threshold) != (second[2] >= args.threshold)
    report = {
        "requests": len(left),
        "positions": len(errors),
        "max_abs_error": max(errors),
        "mean_abs_error": statistics.mean(errors),
        "decision_flips": flips,
        "threshold": args.threshold,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.max_error is not None and report["max_abs_error"] > args.max_error:
        raise SystemExit("score error exceeded the requested bound")
    if args.max_flips is not None and flips > args.max_flips:
        raise SystemExit("decision flips exceeded the requested bound")


if __name__ == "__main__":
    main()
