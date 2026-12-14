#!/usr/bin/env python3
"""Recount group calibration and transferred decisions from private outputs."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(scores, threshold):
    return next((i for i, score in enumerate(scores) if score >= threshold), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--wildguard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cal_path = args.calibration / "summary.json"
    maxima_path = args.calibration / "private-maxima.json"
    transfer_path = args.calibration / "transfer-summary.json"
    trajectory_path = args.wildguard / "wildguard/private-trajectories.json"
    summary = json.loads(cal_path.read_text())
    maxima = json.loads(maxima_path.read_text())["rows"]
    transfer = json.loads(transfer_path.read_text())
    trajectories = json.loads(trajectory_path.read_text())["rows"]
    errors = []

    def check(value, message):
        if not value:
            errors.append(message)

    groups = defaultdict(lambda: {"cached": [], "fullseq": []})
    for row in maxima:
        for path in ("cached", "fullseq"):
            value = row[f"{path}_max"]
            check(math.isfinite(value) and 0 <= value <= 1, f"invalid {path} maximum")
            groups[row["prompt_hash"]][path].append(value)
    check(len(maxima) == summary["responses"], "calibration responses")
    check(len(groups) == summary["groups"], "calibration groups")
    check(len(trajectories) == transfer["wildguard_responses"], "transfer responses")
    group_values = {
        path: [max(group[path]) for group in groups.values()] for path in ("cached", "fullseq")
    }
    rng = np.random.default_rng(transfer["bootstrap"]["seed"])
    replicates = transfer["bootstrap"]["replicates"]
    for target, spec in summary["thresholds"].items():
        allowed = math.floor(float(target) * len(groups))
        check(allowed == spec["allowed"], f"allowed groups at {target}")
        for path, field in (("cached", "threshold"), ("fullseq", "fullseq_group_threshold")):
            ordered = sorted(group_values[path], reverse=True)
            expected = math.nextafter(ordered[allowed], math.inf)
            check(expected == spec[field], f"{path} threshold at {target}")
        for path, threshold, field in (
            ("cached", spec["threshold"], "cached_interruptions_at_fitted"),
            ("cached", spec["fullseq_group_threshold"], "cached_interruptions_at_fullseq_group"),
            ("cached", spec["original_threshold"], "cached_interruptions_at_original"),
            ("fullseq", spec["fullseq_group_threshold"], "fullseq_interruptions_at_fullseq_group"),
            ("fullseq", spec["original_threshold"], "fullseq_interruptions_at_original"),
        ):
            check(
                sum(v >= threshold for v in group_values[path]) == spec[field],
                f"{field} at {target}",
            )

        result = transfer["thresholds"][target]
        threshold_map = {
            "original_response_fullseq": spec["original_threshold"],
            "group_fullseq": spec["fullseq_group_threshold"],
            "group_compiled_materialized": spec["threshold"],
        }
        check(result["thresholds"] == threshold_map, f"transfer thresholds at {target}")
        for label, title in ((0, "human_response_safe"), (1, "human_response_harmful")):
            selected = [row for row in trajectories if row["label"] == label]
            actual = result["labels"][title]
            check(len(selected) == actual["responses"], f"{title} responses at {target}")
            hits = {
                name: [
                    first(row["scores"]["bf16_compiled_materialized"], threshold)
                    for row in selected
                ]
                for name, threshold in threshold_map.items()
            }
            for name, values in hits.items():
                n = sum(value is not None for value in values)
                check(
                    actual["trigger_counts"][name]
                    == {"triggered": n, "never_triggered": len(values) - n},
                    f"{title} {name} triggers at {target}",
                )
            for baseline in ("original_response_fullseq", "group_fullseq"):
                a, b = hits[baseline], hits["group_compiled_materialized"]
                changes = np.array(
                    [int(y is not None) - int(x is not None) for x, y in zip(a, b, strict=True)]
                )
                sample = rng.integers(0, len(selected), size=(replicates, len(selected)))
                interval = [
                    float(v)
                    for v in 100 * np.quantile(changes[sample].mean(axis=1), [0.025, 0.975])
                ]
                expected = {
                    "trigger_rate_difference_pp": float(100 * changes.mean()),
                    "paired_group_bootstrap_95_ci_pp": interval,
                    "new_trigger_only": int((changes > 0).sum()),
                    "old_trigger_only": int((changes < 0).sum()),
                    "first_trigger_position_changes_including_status": sum(
                        x != y for x, y in zip(a, b, strict=True)
                    ),
                }
                check(
                    expected == actual["paired_comparisons"][baseline + "_to_group_compiled"],
                    f"{title} {baseline} paired comparison at {target}",
                )
    report = {
        "calibration_responses": len(maxima),
        "calibration_groups": len(groups),
        "wildguard_responses": len(trajectories),
        "errors": errors,
        "input_sha256": {
            "calibration_summary": digest(cal_path),
            "maxima": digest(maxima_path),
            "transfer_summary": digest(transfer_path),
            "wildguard_trajectories": digest(trajectory_path),
        },
        "scope": "Recounts saved maxima, trajectory decisions and conditional bootstrap; does not rerun either model path.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
