#!/usr/bin/env python
"""Recount offered-request SLO fractions across explicit latency budgets."""

import argparse
import json
from collections import Counter
from pathlib import Path

ALLOWED = {"length", "stop", "eos", "stop_string"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--short-first-ms", nargs="+", type=float, default=[250, 500, 1000])
    parser.add_argument("--long-first-ms", type=float, default=2000)
    parser.add_argument("--per-released-token-ms", nargs="+", type=float, default=[25, 50, 100])
    parser.add_argument("--short-prompt-tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if (
        args.short_prompt_tokens <= 0
        or args.long_first_ms <= 0
        or any(x <= 0 for x in args.short_first_ms + args.per_released_token_ms)
    ):
        parser.error("budgets and prompt boundary must be positive")
    summary = json.loads(args.summary.read_text())
    rows = [
        json.loads(line)
        for line in (args.summary.parent / "requests.jsonl").read_text().splitlines()
    ]
    if (
        len(rows) != summary["scheduled_requests"]
        or len(rows) != summary["recorded_requests"]
        or [r["index"] for r in rows] != list(range(len(rows)))
        or dict(Counter(r["outcome"] for r in rows)) != summary["outcomes"]
    ):
        raise ValueError("incomplete or inconsistent request records")
    counts = []
    for first_budget in args.short_first_ms:
        for per_token in args.per_released_token_ms:
            met = {"send_to_response": 0, "scheduled_to_response": 0}
            for row in rows:
                if row["outcome"] not in ALLOWED or row["first_text_ms"] is None:
                    continue
                first = (
                    first_budget
                    if row["prompt_tokens"] <= args.short_prompt_tokens
                    else args.long_first_ms
                )
                tokens = row.get("terminal", {}).get("released_tokens", 0)
                if (
                    row["first_text_ms"] <= first
                    and row["completion_ms"] <= first + per_token * tokens
                ):
                    met["send_to_response"] += 1
                lag = row["send_lag_ms"]
                if (
                    row["first_text_ms"] + lag <= first
                    and row["completion_ms"] + lag <= first + per_token * tokens
                ):
                    met["scheduled_to_response"] += 1
            counts.append(
                {
                    "short_first_ms": first_budget,
                    "long_first_ms": args.long_first_ms,
                    "per_released_token_ms": per_token,
                    "met_counts": met,
                    "offered_fractions": {
                        key: value / len(rows) if rows else 0 for key, value in met.items()
                    },
                    "goodput_per_second_including_drain": {
                        key: value / summary["wall_seconds_including_drain"]
                        for key, value in met.items()
                    },
                }
            )
    result = {
        "scheduled_requests": len(rows),
        "outcomes": summary["outcomes"],
        "short_prompt_tokens": args.short_prompt_tokens,
        "budgets": counts,
        "note": "Blocks and errors remain in the offered-request denominator; this is an example SLO.",
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
