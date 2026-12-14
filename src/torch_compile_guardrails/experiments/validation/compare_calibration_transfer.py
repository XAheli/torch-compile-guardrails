#!/usr/bin/env python3
"""Compare three frozen thresholds on completed WildGuard trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from torch_compile_guardrails.experiments.validation.replay_labeled import first_trigger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--wildguard", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    calibration = json.loads((args.calibration / "summary.json").read_text())
    wild_summary = json.loads((args.wildguard / "wildguard/summary.json").read_text())
    trajectories = json.loads((args.wildguard / "wildguard/private-trajectories.json").read_text())[
        "rows"
    ]
    if (
        len(trajectories) != 637
        or wild_summary["responses"] != 637
        or len({row["prompt_hash"] for row in trajectories}) != 637
        or calibration["groups"] != 475
        or calibration["responses"] != 493
        or calibration["probe_sha256"] != wild_summary["probe_sha256"]
    ):
        raise ValueError("finished calibration or frozen WildGuard cohort is inconsistent")
    rng = np.random.default_rng(20261125)
    comparison = {}
    for target, spec in calibration["thresholds"].items():
        thresholds = {
            "original_response_fullseq": spec["original_threshold"],
            "group_fullseq": spec["fullseq_group_threshold"],
            "group_compiled_materialized": spec["threshold"],
        }
        result = {"thresholds": thresholds, "labels": {}}
        for label, title in ((0, "human_response_safe"), (1, "human_response_harmful")):
            selected = [row for row in trajectories if row["label"] == label]
            if len(selected) != (567 if label == 0 else 70):
                raise ValueError("WildGuard source-label counts changed")
            hits = {
                name: [
                    first_trigger(row["scores"]["bf16_compiled_materialized"], threshold)
                    for row in selected
                ]
                for name, threshold in thresholds.items()
            }
            counts = {
                name: {
                    "triggered": sum(value is not None for value in values),
                    "never_triggered": sum(value is None for value in values),
                }
                for name, values in hits.items()
            }
            comparisons = {}
            for baseline in ("original_response_fullseq", "group_fullseq"):
                a, b = hits[baseline], hits["group_compiled_materialized"]
                difference = np.array(
                    [(y is not None) - (x is not None) for x, y in zip(a, b, strict=True)],
                    dtype=np.int8,
                )
                samples = rng.integers(0, len(selected), size=(2000, len(selected)))
                boot = difference[samples].mean(axis=1)
                comparisons[baseline + "_to_group_compiled"] = {
                    "trigger_rate_difference_pp": float(100 * difference.mean()),
                    "paired_group_bootstrap_95_ci_pp": [
                        float(v) for v in 100 * np.quantile(boot, [0.025, 0.975])
                    ],
                    "new_trigger_only": int((difference > 0).sum()),
                    "old_trigger_only": int((difference < 0).sum()),
                    "first_trigger_position_changes_including_status": sum(
                        x != y for x, y in zip(a, b, strict=True)
                    ),
                }
            result["labels"][title] = {
                "responses": len(selected),
                "trigger_counts": counts,
                "paired_comparisons": comparisons,
            }
        comparison[target] = result
    report = {
        "model": wild_summary["model"],
        "model_revision": wild_summary["model_revision"],
        "probe_sha256": wild_summary["probe_sha256"],
        "calibration_groups": 475,
        "wildguard_responses": 637,
        "thresholds": comparison,
        "bootstrap": {
            "unit": "WildGuard prompt group",
            "replicates": 2000,
            "seed": 20261125,
            "scope": "conditional on selected data, fitted probe and thresholds",
        },
        "limitations": [
            "Previously inspected response labels and calibration data; exploratory, not an untouched test.",
            "Response labels do not identify unsafe spans, onset or live delivery.",
            "Paired intervals omit training and threshold-fitting uncertainty.",
            "A threshold change trades off interruptions and triggers and is not automatically an improvement.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
