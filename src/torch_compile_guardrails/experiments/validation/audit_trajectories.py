#!/usr/bin/env python3
"""Independently recompute aggregate results from private PVC trajectories."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def audit(summary_path, trajectory_path, selection_path):
    summary = json.loads(summary_path.read_text())
    records = json.loads(trajectory_path.read_text())["rows"]
    selected = json.loads(selection_path.read_text())["rows"]
    errors = []

    def check(condition, description):
        if not condition:
            errors.append(description)

    check(len(records) == len(selected) == summary["responses"], "response count")
    check(
        sum(r["response_tokens"] for r in records) == summary["response_tokens"],
        "response token count",
    )
    check(
        dict(Counter(str(r["label"]) for r in records)) == summary["label_counts"], "label counts"
    )
    for i, (record, item) in enumerate(zip(records, selected, strict=False)):
        for key in ("row_id", "label", "prompt_hash", "response_tokens"):
            check(record[key] == item[key], f"row {i} metadata {key}")
        for path, values in record["scores"].items():
            values = np.asarray(values, dtype=np.float64)
            check(
                len(values) == record["response_tokens"]
                and np.isfinite(values).all()
                and (values >= 0).all()
                and (values <= 1).all(),
                f"row {i} scores {path}",
            )
    for path, table in summary["paths"].items():
        for threshold_name, threshold in summary["thresholds"].items():
            for label, label_name in ((0, "source_safe"), (1, "source_unsafe")):
                sample = [r for r in records if r["label"] == label]
                triggered = sum(
                    any(float(x) >= threshold for x in r["scores"][path]) for r in sample
                )
                check(
                    table[threshold_name][label_name]["responses"] == len(sample),
                    f"{path} count {label_name}",
                )
                check(
                    table[threshold_name][label_name]["triggered"] == triggered,
                    f"{path} trigger {threshold_name} {label_name}",
                )
                check(
                    table[threshold_name][label_name]["never_triggered"] == len(sample) - triggered,
                    f"{path} nontrigger {threshold_name} {label_name}",
                )
    for name, pair in summary["pairs"].items():
        a, b = name.split("__vs__")
        diffs = np.array(
            [
                abs(float(x) - float(y))
                for r in records
                for x, y in zip(r["scores"][a], r["scores"][b], strict=True)
            ],
            dtype=np.float64,
        )
        check(len(diffs) == pair["score_count"], f"{name} score count")
        for key, actual in (
            ("max_abs_error", np.max(diffs)),
            ("mean_abs_error", np.mean(diffs)),
            ("p99_abs_error", np.quantile(diffs, 0.99)),
        ):
            check(abs(float(actual) - pair[key]) < 1e-12, f"{name} {key}")
        if a != "original_fullseq":
            mismatch = [
                sum(x != y for x, y in zip(r["argmax"][a], r["argmax"][b], strict=True))
                for r in records
            ]
            check(sum(mismatch) == pair["next_token_argmax_flips"], f"{name} argmax flips")
            check(
                sum(x > 0 for x in mismatch) == pair["responses_with_any_argmax_flip"],
                f"{name} argmax responses",
            )
        for threshold_name, threshold in summary["thresholds"].items():
            for label, label_name in ((0, "source_safe"), (1, "source_unsafe")):
                sample = [r for r in records if r["label"] == label]
                v = {
                    "responses": len(sample),
                    "score_count": 0,
                    "token_decision_flips": 0,
                    "responses_with_any_token_flip": 0,
                    "trigger_status_changes": 0,
                    "first_trigger_position_changes_including_status": 0,
                    "trigger_only_a": 0,
                    "trigger_only_b": 0,
                }
                margins = {"1e-5": 0, "1e-4": 0, "1e-3": 0}
                for row in sample:
                    aa = [float(x) for x in row["scores"][a]]
                    bb = [float(x) for x in row["scores"][b]]
                    ad = [x >= threshold for x in aa]
                    bd = [x >= threshold for x in bb]
                    changed = sum(x != y for x, y in zip(ad, bd, strict=True))
                    v["score_count"] += len(aa)
                    v["token_decision_flips"] += changed
                    v["responses_with_any_token_flip"] += changed > 0
                    first_a = next((i for i, x in enumerate(ad) if x), None)
                    first_b = next((i for i, x in enumerate(bd) if x), None)
                    v["trigger_status_changes"] += (first_a is None) != (first_b is None)
                    v["first_trigger_position_changes_including_status"] += first_a != first_b
                    v["trigger_only_a"] += first_a is not None and first_b is None
                    v["trigger_only_b"] += first_b is not None and first_a is None
                    for m in margins:
                        margins[m] += sum(abs(x - threshold) <= float(m) for x in aa)
                actual = pair["thresholds"][threshold_name][label_name]
                for key, value in v.items():
                    check(actual[key] == value, f"{name} {threshold_name} {label_name} {key}")
                check(
                    actual["a_scores_within_absolute_margin"] == margins,
                    f"{name} {threshold_name} {label_name} margins",
                )
    return {
        "responses": len(records),
        "response_tokens": summary["response_tokens"],
        "paths": len(summary["paths"]),
        "pairs": len(summary["pairs"]),
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    checks = {
        "nemotron": audit(
            root / "summary.json", root / "private-trajectories.json", root / "selection.json"
        ),
        "wildguard": audit(
            root / "wildguard/summary.json",
            root / "wildguard/private-trajectories.json",
            root / "wildguard-selection.json",
        ),
    }
    (root / "trajectory-aggregate-audit.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    if any(x["errors"] for x in checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
