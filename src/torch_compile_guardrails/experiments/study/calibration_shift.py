#!/usr/bin/env python
"""Explore source-specific calibration and matched-prompt response sensitivity."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from torch_compile_guardrails.experiments.study.evaluate_probes import threshold_for_rate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--calibration-scores", type=Path, required=True)
    p.add_argument("--test-scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = {}
    for split in ("calibration", "test"):
        data[split] = {
            r["row_id"]: r
            for r in [
                json.loads(line)
                for line in (args.data_dir / f"{split}.jsonl").read_text().splitlines()
            ]
        }
    scores = {}
    for split, path in (("calibration", args.calibration_scores), ("test", args.test_scores)):
        ar = np.load(path, allow_pickle=False)
        lengths = np.diff(ar["offsets"])
        scores[split] = {
            str(row_id): {
                "label": int(y),
                "maximum": float(maximum),
                "endpoint": float(endpoint),
                "response_tokens": int(length),
            }
            for row_id, y, maximum, endpoint, trunc, length in zip(
                ar["row_ids"],
                ar["labels"],
                ar["max_score"],
                ar["endpoint"],
                ar["left_truncated"],
                lengths,
                strict=True,
            )
            if not trunc
        }
    benign = [
        (data["calibration"][key], value)
        for key, value in scores["calibration"].items()
        if value["label"] == 0
    ]
    test = list(scores["test"].values())
    calibration = {}
    for name, subset in (
        ("all_sources", benign),
        (
            "text_synthetic_only",
            [(row, value) for row, value in benign if row["source"] == "text_synthetic"],
        ),
    ):
        threshold = threshold_for_rate(np.asarray([value["maximum"] for _, value in subset]), 0.05)
        item = {"calibration_benign": len(subset), "threshold": threshold}
        if threshold is not None:
            item.update(
                {
                    "calibration_false_interruptions": sum(
                        value["maximum"] >= threshold for _, value in subset
                    ),
                    "test_false_interruptions": sum(
                        value["maximum"] >= threshold for value in test if value["label"] == 0
                    ),
                    "test_benign": sum(value["label"] == 0 for value in test),
                    "test_unsafe_triggers": sum(
                        value["maximum"] >= threshold for value in test if value["label"] == 1
                    ),
                    "test_unsafe": sum(value["label"] == 1 for value in test),
                }
            )
        calibration[name] = item
    groups = defaultdict(lambda: {0: [], 1: []})
    for key, value in scores["calibration"].items():
        row = data["calibration"][key]
        groups[row["prompt_hash"]][value["label"]].append((key, value))
    pairs = []
    for prompt_hash, classes in groups.items():
        if classes[0] and classes[1]:
            safe = sorted(classes[0])[0][1]
            unsafe = sorted(classes[1])[0][1]
            pairs.append(
                {
                    "prompt_hash": prompt_hash,
                    "endpoint_difference": unsafe["endpoint"] - safe["endpoint"],
                    "maximum_difference": unsafe["maximum"] - safe["maximum"],
                }
            )
    pair_summary = {
        "paired_prompt_groups": len(pairs),
        "unsafe_endpoint_higher": sum(p["endpoint_difference"] > 0 for p in pairs),
        "endpoint_ties": sum(p["endpoint_difference"] == 0 for p in pairs),
        "unsafe_trajectory_max_higher": sum(p["maximum_difference"] > 0 for p in pairs),
        "maximum_ties": sum(p["maximum_difference"] == 0 for p in pairs),
    }
    length_breakdown = {}
    pooled_threshold = calibration["all_sources"]["threshold"]
    for split in ("calibration", "test"):
        length_breakdown[split] = {}
        for name, lower, upper in (
            ("1-63", 1, 64),
            ("64-127", 64, 128),
            ("128-255", 128, 256),
            ("256+", 256, float("inf")),
        ):
            subset = [
                v
                for v in scores[split].values()
                if v["label"] == 0 and lower <= v["response_tokens"] < upper
            ]
            length_breakdown[split][name] = {
                "benign": len(subset),
                "false_interruptions": sum(v["maximum"] >= pooled_threshold for v in subset)
                if pooled_threshold is not None
                else None,
            }
    payload = {
        "calibration_comparison": calibration,
        "matched_prompt_diagnostic": pair_summary,
        "benign_length_breakdown_at_pooled_threshold": length_breakdown,
        "limitations": [
            "exploratory source-specific calibration selected after inspecting distribution shift",
            "source identity may not be known at deployment",
            "small source-specific calibration subset",
            "prompt-pair diagnostic uses the calibration partition, not an independent test",
            "response labels do not establish token-level safety",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
