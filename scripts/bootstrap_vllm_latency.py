#!/usr/bin/env python
"""Compare paired sessions with a paired time-block and session bootstrap."""

import argparse
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vllm_runs import validate_session_group, validate_session_pair
from recount_vllm_run import quantile

ALLOWED = {"length", "stop", "eos", "stop_string"}
METRICS = (
    "first_text_p50_ms",
    "first_text_p95_ms",
    "completion_p50_ms",
    "completion_p95_ms",
    "scheduled_first_text_p50_ms",
    "scheduled_first_text_p95_ms",
    "scheduled_completion_p50_ms",
    "scheduled_completion_p95_ms",
    "paired_first_text_median_ms",
)


def read_pair(left_path, right_path, block_seconds):
    left = json.loads(left_path.read_text())
    right = json.loads(right_path.read_text())
    validate_session_pair(left, right)
    duration = left["measurement_seconds"]
    blocks = round(duration / block_seconds)
    if blocks < 3 or not math.isclose(duration, blocks * block_seconds, abs_tol=1e-8):
        raise ValueError("duration must contain at least three complete time blocks")
    rows = []
    for path, summary in ((left_path, left), (right_path, right)):
        records = [
            json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()
        ]
        if (
            len(records) != summary["scheduled_requests"]
            or len(records) != summary["recorded_requests"]
            or [r["index"] for r in records] != list(range(len(records)))
            or dict(Counter(r["outcome"] for r in records)) != summary["outcomes"]
        ):
            raise ValueError(f"incomplete or inconsistent request records: {path}")
        rows.append(records)
    if len(rows[0]) != len(rows[1]):
        raise ValueError("paired sessions contain different request counts")
    groups = [[] for _ in range(blocks)]
    for a, b in zip(*rows, strict=True):
        for key in ("index", "workload_id", "scheduled_s", "prompt_tokens", "max_tokens"):
            if a[key] != b[key]:
                raise ValueError(f"paired request manifest differs in {key}")
        if not 0 <= a["scheduled_s"] < duration:
            raise ValueError("arrival lies outside the measurement window")
        groups[min(int(a["scheduled_s"] / block_seconds), blocks - 1)].append((a, b))
    return left, right, groups


def measure(groups):
    first = [[], []]
    completion = [[], []]
    scheduled_first = [[], []]
    scheduled_completion = [[], []]
    paired_first = []
    for group in groups:
        for pair in group:
            for side, row in enumerate(pair):
                if row["outcome"] in ALLOWED:
                    if row["first_text_ms"] is not None:
                        first[side].append(row["first_text_ms"])
                        scheduled_first[side].append(row["first_text_ms"] + row["send_lag_ms"])
                    completion[side].append(row["completion_ms"])
                    scheduled_completion[side].append(row["completion_ms"] + row["send_lag_ms"])
            a, b = pair
            if (
                a["outcome"] in ALLOWED
                and b["outcome"] in ALLOWED
                and a["first_text_ms"] is not None
                and b["first_text_ms"] is not None
            ):
                paired_first.append(b["first_text_ms"] - a["first_text_ms"])
    if not all(first) or not all(completion) or not paired_first:
        return None
    values = {}
    for label, samples in (
        ("first_text", first),
        ("completion", completion),
        ("scheduled_first_text", scheduled_first),
        ("scheduled_completion", scheduled_completion),
    ):
        for name, probability in (("p50", 0.5), ("p95", 0.95)):
            lval, rval = (quantile(side, probability) for side in samples)
            values[f"{label}_{name}_ms"] = rval - lval
    values["paired_first_text_median_ms"] = statistics.median(paired_first)
    return values


def prepare_groups(groups):
    prepared = []
    for group in groups:
        samples = {
            name: [[], []]
            for name in ("first", "completion", "scheduled_first", "scheduled_completion")
        }
        paired = []
        for left, right in group:
            for side, row in enumerate((left, right)):
                if row["outcome"] in ALLOWED:
                    if row["first_text_ms"] is not None:
                        samples["first"][side].append(row["first_text_ms"])
                        samples["scheduled_first"][side].append(
                            row["first_text_ms"] + row["send_lag_ms"]
                        )
                    samples["completion"][side].append(row["completion_ms"])
                    samples["scheduled_completion"][side].append(
                        row["completion_ms"] + row["send_lag_ms"]
                    )
            if (
                left["outcome"] in ALLOWED
                and right["outcome"] in ALLOWED
                and left["first_text_ms"] is not None
                and right["first_text_ms"] is not None
            ):
                paired.append(right["first_text_ms"] - left["first_text_ms"])
        prepared.append(
            {
                **{
                    key: tuple(np.asarray(side, dtype=np.float64) for side in value)
                    for key, value in samples.items()
                },
                "paired": np.asarray(paired, dtype=np.float64),
            }
        )
    return prepared


def measure_prepared(groups):
    if not groups:
        return None
    samples = {}
    for key in ("first", "completion", "scheduled_first", "scheduled_completion"):
        samples[key] = tuple(
            np.concatenate([group[key][side] for group in groups]) for side in (0, 1)
        )
    paired = np.concatenate([group["paired"] for group in groups])
    if (
        any(not side.size for name in ("first", "completion") for side in samples[name])
        or not paired.size
    ):
        return None

    def value_at(values, probability):
        index = (len(values) - 1) * probability
        low, high = math.floor(index), math.ceil(index)
        partitioned = np.partition(values, (low, high))
        return float(partitioned[low] + (partitioned[high] - partitioned[low]) * (index - low))

    values = {}
    for label, key in (
        ("first_text", "first"),
        ("completion", "completion"),
        ("scheduled_first_text", "scheduled_first"),
        ("scheduled_completion", "scheduled_completion"),
    ):
        for name, probability in (("p50", 0.5), ("p95", 0.95)):
            left, right = (value_at(side, probability) for side in samples[key])
            values[f"{label}_{name}_ms"] = right - left
    values["paired_first_text_median_ms"] = float(np.median(paired))
    return values


def bootstrap(pairs, repetitions, seed):
    rng = random.Random(seed)
    prepared = [prepare_groups(pair[2]) for pair in pairs]
    estimates = [measure_prepared(groups) for groups in prepared]
    if any(value is None for value in estimates):
        raise ValueError("each session needs successful matched requests")
    samples = {name: [] for name in METRICS}
    rejected = 0
    while len(samples[METRICS[0]]) < repetitions:
        drawn = []
        for _ in pairs:
            groups = rng.choice(prepared)
            value = measure_prepared(rng.choices(groups, k=len(groups)))
            if value is None:
                break
            drawn.append(value)
        if len(drawn) != len(pairs):
            rejected += 1
            if rejected > max(10, repetitions // 100):
                raise ValueError("too many bootstrap draws have no successful requests")
            continue
        for name in METRICS:
            samples[name].append(statistics.median(v[name] for v in drawn))
    return {
        name: {
            "paired_session_differences": [v[name] for v in estimates],
            "median_paired_session_difference": statistics.median(v[name] for v in estimates),
            "conditional_session_and_block_bootstrap_95": [
                quantile(samples[name], 0.025),
                quantile(samples[name], 0.975),
            ],
        }
        for name in METRICS
    }, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-seconds", type=float, default=60)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(args.baseline) != len(args.candidate) or len(args.baseline) < 3:
        raise ValueError("at least three paired sessions are required")
    if args.block_seconds <= 0 or args.repetitions < 100:
        raise ValueError("positive block length and at least 100 repetitions required")
    pairs = [
        read_pair(a, b, args.block_seconds)
        for a, b in zip(args.baseline, args.candidate, strict=True)
    ]
    for side in (0, 1):
        validate_session_group([pair[side] for pair in pairs])
    comparisons, rejected = bootstrap(pairs, args.repetitions, args.seed)
    report = {
        "sessions": len(pairs),
        "block_seconds": args.block_seconds,
        "blocks_per_session": len(pairs[0][2]),
        "repetitions": args.repetitions,
        "seed": args.seed,
        "rejected_bootstrap_draws": rejected,
        "outcomes": [
            {"baseline": pair[0]["outcomes"], "candidate": pair[1]["outcomes"]} for pair in pairs
        ],
        "interpretation": (
            "Conditional on the measured workload and successful requests; "
            "time-block resampling assumes approximate stationarity and blocks "
            "long enough for dependence. Inspect backlog and errors separately."
        ),
        "comparisons": comparisons,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
