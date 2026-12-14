#!/usr/bin/env python3
"""Independently recount completed session timings without exporting requests."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

CONDITIONS = (
    "bare_immediate",
    "bare_consumed",
    "score_no_read",
    "score_read_allow",
    "approval",
    "approval_packed",
    "approval_ascii_sink",
    "buffer16",
    "quarantine",
)
PAIRS = (
    ("bare_consumed", "score_no_read"),
    ("score_no_read", "score_read_allow"),
    ("score_read_allow", "approval"),
    ("bare_immediate", "approval"),
    ("approval", "approval_packed"),
    ("approval", "approval_ascii_sink"),
    ("approval", "buffer16"),
    ("approval", "quarantine"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values, statistic, rng, replicates):
    estimates = []
    for _ in range(replicates):
        sessions = rng.integers(0, values.shape[0], size=values.shape[0])
        prompts = rng.integers(0, values.shape[1], size=values.shape[1])
        sample = values[np.ix_(sessions, prompts)].reshape(-1)
        sample = sample[np.isfinite(sample)]
        if len(sample):
            estimates.append(float(statistic(sample)))
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])] if estimates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary_path = args.run / "summary.json"
    session_paths = [args.run / f"session-{i}.json" for i in range(5)]
    summary = json.loads(summary_path.read_text())
    sessions = [json.loads(path.read_text()) for path in session_paths]
    errors = []

    def check(value, message):
        if not value:
            errors.append(message)

    records = {}
    for number, session in enumerate(sessions):
        check(session["session"] == number and not session["failures"], f"session {number} status")
        for row in session["records"]:
            key = (number, row["condition"], row["prompt_index"])
            check(key not in records, "duplicate request")
            records[key] = row
    expected = {(n, mode, prompt) for n in range(5) for mode in CONDITIONS for prompt in range(100)}
    if set(records) != expected:
        raise ValueError("missing, duplicate or unexpected request keys")
    rng = np.random.default_rng(summary["bootstrap"]["seed"])
    replicates = summary["bootstrap"]["replicates"]

    def matrix(mode, field):
        return np.asarray(
            [
                [
                    records[(session, mode, prompt)][field]
                    if records[(session, mode, prompt)][field] is not None
                    else np.nan
                    for prompt in range(100)
                ]
                for session in range(5)
            ],
            dtype=np.float64,
        )

    for mode in CONDITIONS:
        first, total, cpu = (
            matrix(mode, field) for field in ("first_text_ms", "elapsed_ms", "cpu_ms")
        )
        rows = [records[(n, mode, prompt)] for n in range(5) for prompt in range(100)]
        visible = first[np.isfinite(first)]
        chunks = [value for row in rows for value in row["inter_chunk_ms"]]
        released = sum(row["released_tokens"] for row in rows)
        actual = {
            "requests": len(rows),
            "first_text_observed": len(visible),
            "first_text_median_ms": float(np.median(visible)) if len(visible) else None,
            "first_text_p95_ms": float(np.quantile(visible, 0.95)) if len(visible) else None,
            "first_text_p95_two_level_bootstrap_95_ci_ms": interval(
                first, lambda a: np.quantile(a, 0.95), rng, replicates
            ),
            "completion_median_ms": float(np.median(total)),
            "cpu_median_ms": float(np.median(cpu)),
            "inter_chunk_median_ms": float(np.median(chunks)) if chunks else None,
            "inter_chunk_p95_ms": float(np.quantile(chunks, 0.95)) if chunks else None,
            "stops": dict(Counter(row["stop_reason"] for row in rows)),
            "invalid_scores": sum(row["invalid_scores"] for row in rows),
            "sink_fallbacks": sum(row["sink_fallback"] is True for row in rows),
            "released_tokens": released,
            "serialized_requests_per_second": float(len(rows) * 1000 / total.sum()),
            "serialized_released_tokens_per_second": float(released * 1000 / total.sum()),
            "median_per_session_first_text_ms": [
                float(np.nanmedian(first[i])) if np.isfinite(first[i]).any() else None
                for i in range(5)
            ],
        }
        check(actual == summary["conditions"][mode], f"condition {mode}")
    for left, right in PAIRS:
        delta = matrix(right, "first_text_ms") - matrix(left, "first_text_ms")
        visible = delta[np.isfinite(delta)]
        pairs = [
            (records[(n, left, i)], records[(n, right, i)]) for n in range(5) for i in range(100)
        ]
        both_length = [(a, b) for a, b in pairs if a["stop_reason"] == b["stop_reason"] == "length"]

        def different(a, b):
            return (
                a["generated_token_sha256"] != b["generated_token_sha256"]
                or a["text_sha256"] != b["text_sha256"]
            )

        actual = {
            "paired_first_text_n": len(visible),
            "median_first_text_difference_ms": float(np.median(visible)) if len(visible) else None,
            "median_difference_two_level_bootstrap_95_ci_ms": interval(
                delta, np.median, rng, replicates
            ),
            "both_length_completions": len(both_length),
            "token_or_text_hash_mismatches": sum(different(a, b) for a, b in both_length),
            "all_pairs": len(pairs),
            "stop_reason_disagreements": sum(
                a["stop_reason"] != b["stop_reason"] for a, b in pairs
            ),
            "all_pairs_token_or_text_hash_disagreements": sum(different(a, b) for a, b in pairs),
        }
        check(actual == summary["paired"][f"{right}_minus_{left}"], f"pair {left} vs {right}")
    report = {
        "sessions": len(sessions),
        "requests": len(records),
        "conditions": len(CONDITIONS),
        "pairs": len(PAIRS),
        "errors": errors,
        "input_sha256": {
            "summary": digest(summary_path),
            **{p.name: digest(p) for p in session_paths},
        },
        "scope": "Recounts recorded request metrics, hashes and conditional bootstrap; does not rerun inference.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
