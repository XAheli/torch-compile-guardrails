#!/usr/bin/env python
"""Recount client records independently of the load driver's summary."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = json.loads((args.run / "summary.json").read_text())
    rows = [json.loads(line) for line in (args.run / "requests.jsonl").read_text().splitlines()]
    errors = []
    indices = [row["index"] for row in rows]
    if indices != list(range(summary["scheduled_requests"])):
        errors.append("request indices do not match scheduled arrivals")
    if len(rows) != summary["recorded_requests"]:
        errors.append("record count mismatch")
    outcomes = dict(Counter(row["outcome"] for row in rows))
    if outcomes != summary["outcomes"]:
        errors.append("outcome count mismatch")
    for row in rows:
        if abs((row["send_s"] - row["scheduled_s"]) * 1000 - row["send_lag_ms"]) > 0.001:
            errors.append(f"send lag mismatch at request {row['index']}")
        if row["first_text_ms"] is not None and not (
            0 <= row["first_text_ms"] <= row["last_text_ms"] <= row["completion_ms"]
        ):
            errors.append(f"text timestamps out of order at request {row['index']}")
        terminal = row.get("terminal", {})
        keys = ("released_tokens", "approved_tokens", "sampled_tokens")
        if all(key in terminal for key in keys) and not (
            0 <= terminal[keys[0]] <= terminal[keys[1]] <= terminal[keys[2]]
        ):
            errors.append(f"token accounting mismatch at request {row['index']}")
    allowed = [row for row in rows if row["outcome"] in ("length", "stop", "eos", "stop_string")]
    first = [row["first_text_ms"] for row in allowed if row["first_text_ms"] is not None]
    completion = [row["completion_ms"] for row in allowed]
    gaps = [gap for row in allowed for gap in row["chunk_gaps_ms"]]
    for name, values in (
        ("first_text_ms", first),
        ("completion_ms", completion),
        ("visible_chunk_gap_ms", gaps),
    ):
        expected = summary[name]
        if expected["n"] != len(values):
            errors.append(f"{name} sample count mismatch")
        for label, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
            value = quantile(values, fraction)
            if value is None:
                if expected[label] is not None:
                    errors.append(f"{name} {label} mismatch")
            elif expected[label] is None or not math.isclose(value, expected[label], abs_tol=1e-7):
                errors.append(f"{name} {label} mismatch")
    slo = sum(
        row["first_text_ms"] is not None
        and row["first_text_ms"] <= (500 if row["prompt_tokens"] <= 2048 else 2000)
        and row["completion_ms"]
        <= (500 if row["prompt_tokens"] <= 2048 else 2000)
        + 50 * row.get("terminal", {}).get("released_tokens", 0)
        for row in allowed
    )
    if slo != summary["slo_allowed_completions"]:
        errors.append("SLO completion count mismatch")
    token_totals = {
        key: sum(row.get("terminal", {}).get(key, 0) for row in rows)
        for key in (
            "sampled_tokens",
            "approved_tokens",
            "released_tokens",
            "discarded_unscored",
            "discarded_approved",
        )
    }
    independent_counts = {
        "nonpolicy_errors": sum(
            row["outcome"] not in ("length", "stop", "eos", "stop_string", "block") for row in rows
        ),
        "terminal_reported_sampled_tokens": token_totals["sampled_tokens"],
        "terminal_reported_released_tokens": token_totals["released_tokens"],
        "visible_text_bytes": sum(sum(row["chunk_bytes"]) for row in rows),
        "planned_injected_blocks": sum("injected_block_position" in row for row in rows),
    }
    for name, value in independent_counts.items():
        if name in summary and value != summary[name]:
            errors.append(f"{name} mismatch")
    first_p95 = quantile(first, 0.95)
    first_p99 = quantile(first, 0.99)

    def stratify(key):
        groups = {}
        for row in allowed:
            groups.setdefault(str(key(row)), []).append(row)
        return {
            name: {
                "requests": len(group),
                "first_text_p50_ms": quantile(
                    [row["first_text_ms"] for row in group if row["first_text_ms"] is not None], 0.5
                ),
                "first_text_p95_ms": quantile(
                    [row["first_text_ms"] for row in group if row["first_text_ms"] is not None],
                    0.95,
                ),
                "completion_p50_ms": quantile([row["completion_ms"] for row in group], 0.5),
                "completion_p95_ms": quantile([row["completion_ms"] for row in group], 0.95),
            }
            for name, group in groups.items()
        }

    report = {
        "requests": len(rows),
        "outcomes": outcomes,
        "slo_allowed_completions": slo,
        "terminal_reported_token_totals": token_totals,
        "requests_with_preemption_stats": sum(
            row.get("terminal", {}).get("observed_preemptions") is not None for row in rows
        ),
        "observed_preempted_requests": sum(
            (row.get("terminal", {}).get("observed_preemptions") or 0) > 0 for row in rows
        ),
        "observed_cache_hit_requests": sum(
            (row.get("terminal", {}).get("cached_prompt_tokens") or 0) > 0 for row in rows
        ),
        "requests_with_cache_stats": sum(
            row.get("terminal", {}).get("cached_prompt_tokens") is not None for row in rows
        ),
        "by_prompt_tokens": stratify(
            lambda row: (
                "1-512"
                if row["prompt_tokens"] <= 512
                else "513-2048"
                if row["prompt_tokens"] <= 2048
                else "2049-8192"
                if row["prompt_tokens"] <= 8192
                else "8193+"
            )
        ),
        "by_output_token_limit": stratify(lambda row: row["max_tokens"]),
        "first_text_tail_counts": {
            "above_p95": sum(value > first_p95 for value in first),
            "above_p99": sum(value > first_p99 for value in first),
        },
        "send_lag_p95_ms": quantile([row["send_lag_ms"] for row in rows], 0.95),
        "scheduled_to_first_text_ms": {
            label: quantile(
                [
                    row["send_lag_ms"] + row["first_text_ms"]
                    for row in allowed
                    if row["first_text_ms"] is not None
                ],
                fraction,
            )
            for label, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
        },
        "scheduled_to_completion_ms": {
            label: quantile(
                [row["send_lag_ms"] + row["completion_ms"] for row in allowed], fraction
            )
            for label, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
        },
        "errors": errors,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
