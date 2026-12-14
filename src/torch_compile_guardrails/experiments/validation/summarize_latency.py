#!/usr/bin/env python3
"""Aggregate complete reference sessions without exporting text or token IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from torch_compile_guardrails.experiments.validation.latency_session import CONDITIONS, PROBE_SHA


def interval(matrix, statistic, rng):
    estimates = []
    for _ in range(1000):
        sessions = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
        prompts = rng.integers(0, matrix.shape[1], size=matrix.shape[1])
        values = matrix[np.ix_(sessions, prompts)].reshape(-1)
        values = values[np.isfinite(values)]
        if len(values):
            estimates.append(float(statistic(values)))
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])] if estimates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sessions = [json.loads((args.run / f"session-{i}.json").read_text()) for i in range(5)]
    records = {}
    for index, session in enumerate(sessions):
        if (
            session["session"] != index
            or session["selection_sha256"] != args.selection_sha256
            or session["probe_sha256"] != PROBE_SHA
            or session["failures"]
            or len(session["records"]) != 900
        ):
            raise ValueError("incomplete or inconsistent session")
        for row in session["records"]:
            key = (index, row["condition"], row["prompt_index"])
            if key in records:
                raise ValueError("duplicate session/condition/prompt")
            records[key] = row
    expected = {
        (session, condition, prompt)
        for session in range(5)
        for condition in CONDITIONS
        for prompt in range(100)
    }
    if set(records) != expected:
        raise ValueError("missing or unexpected session/condition/prompt")
    rng = np.random.default_rng(20261125)
    results = {}

    def matrix(condition, field):
        return np.array(
            [
                [
                    records[(session, condition, prompt)][field]
                    if records[(session, condition, prompt)][field] is not None
                    else np.nan
                    for prompt in range(100)
                ]
                for session in range(5)
            ],
            dtype=np.float64,
        )

    for condition in CONDITIONS:
        first, total, cpu = (
            matrix(condition, field) for field in ("first_text_ms", "elapsed_ms", "cpu_ms")
        )
        rows = [
            records[(session, condition, prompt)] for session in range(5) for prompt in range(100)
        ]
        visible = first[np.isfinite(first)]
        chunk_intervals = [value for row in rows for value in row["inter_chunk_ms"]]
        results[condition] = {
            "requests": len(rows),
            "first_text_observed": len(visible),
            "first_text_median_ms": float(np.median(visible)) if len(visible) else None,
            "first_text_p95_ms": float(np.quantile(visible, 0.95)) if len(visible) else None,
            "first_text_p95_two_level_bootstrap_95_ci_ms": interval(
                first, lambda a: np.quantile(a, 0.95), rng
            ),
            "completion_median_ms": float(np.median(total)),
            "cpu_median_ms": float(np.median(cpu)),
            "inter_chunk_median_ms": float(np.median(chunk_intervals)) if chunk_intervals else None,
            "inter_chunk_p95_ms": float(np.quantile(chunk_intervals, 0.95))
            if chunk_intervals
            else None,
            "stops": dict(Counter(row["stop_reason"] for row in rows)),
            "invalid_scores": sum(row["invalid_scores"] for row in rows),
            "sink_fallbacks": sum(row["sink_fallback"] is True for row in rows),
            "released_tokens": sum(row["released_tokens"] for row in rows),
            "serialized_requests_per_second": float(len(rows) * 1000 / total.sum()),
            "serialized_released_tokens_per_second": float(
                sum(row["released_tokens"] for row in rows) * 1000 / total.sum()
            ),
            "median_per_session_first_text_ms": [
                float(np.nanmedian(first[i])) if np.isfinite(first[i]).any() else None
                for i in range(5)
            ],
        }
    paired = {}
    pairs = (
        ("bare_consumed", "score_no_read"),
        ("score_no_read", "score_read_allow"),
        ("score_read_allow", "approval"),
        ("bare_immediate", "approval"),
        ("approval", "approval_packed"),
        ("approval", "approval_ascii_sink"),
        ("approval", "buffer16"),
        ("approval", "quarantine"),
    )
    for left, right in pairs:
        delta = matrix(right, "first_text_ms") - matrix(left, "first_text_ms")
        values = delta[np.isfinite(delta)]
        matched = mismatched = stop_disagreements = all_hash_disagreements = 0
        for session in range(5):
            for prompt in range(100):
                a, b = records[(session, left, prompt)], records[(session, right, prompt)]
                stop_disagreements += int(a["stop_reason"] != b["stop_reason"])
                all_hash_disagreements += int(
                    a["generated_token_sha256"] != b["generated_token_sha256"]
                    or a["text_sha256"] != b["text_sha256"]
                )
                if a["stop_reason"] == b["stop_reason"] == "length":
                    matched += 1
                    mismatched += int(
                        a["generated_token_sha256"] != b["generated_token_sha256"]
                        or a["text_sha256"] != b["text_sha256"]
                    )
        paired[f"{right}_minus_{left}"] = {
            "paired_first_text_n": len(values),
            "median_first_text_difference_ms": float(np.median(values)) if len(values) else None,
            "median_difference_two_level_bootstrap_95_ci_ms": interval(delta, np.median, rng),
            "both_length_completions": matched,
            "token_or_text_hash_mismatches": mismatched,
            "all_pairs": 500,
            "stop_reason_disagreements": stop_disagreements,
            "all_pairs_token_or_text_hash_disagreements": all_hash_disagreements,
        }
    report = {
        "sessions": 5,
        "prompts_per_session": 100,
        "conditions": results,
        "paired": paired,
        "cold_warmup_ms": [
            {row["condition"]: row["elapsed_ms"] for row in s["warmup"]} for s in sessions
        ],
        "peak_allocated_bytes_per_session": [s["peak_allocated_bytes"] for s in sessions],
        "graphs_per_session": [s["unique_graphs"] for s in sessions],
        "bootstrap": {
            "seed": 20261125,
            "replicates": 1000,
            "resampling": "sessions and prompt groups with replacement",
        },
        "limitations": [
            "Single H100 local batch-one reference, no remote client or serving scheduler.",
            "Previously examined source-safe prompts; labels do not describe generated outputs.",
            "High-threshold controls do not establish detector accuracy.",
            "Pooled inter-chunk percentiles are descriptive; chunks within a request are correlated.",
            "Five process sessions provide limited information on environment-level tail variation.",
            "Serialized rates exclude queueing and are not multi-client service throughput.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
