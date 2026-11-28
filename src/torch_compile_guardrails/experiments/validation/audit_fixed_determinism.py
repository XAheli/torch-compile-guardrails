#!/usr/bin/env python3
"""Independently recount fixed-prefix prediction variation."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selection_path, summary_path = args.run / "private-selection.json", args.run / "summary.json"
    cases = json.loads(selection_path.read_text())["cases"]
    summary = json.loads(summary_path.read_text())
    errors = []

    def check(value, description):
        if not value:
            errors.append(description)

    check(summary["selection_sha256"] == sha(selection_path), "selection hash")
    records_by_mode = {}
    for mode in ("default", "strict"):
        path = args.run / mode / "private-records.json"
        condition_path = args.run / mode / "summary.json"
        rows = json.loads(path.read_text())["records"]
        condition = json.loads(condition_path.read_text())
        records = {(row["prompt_index"], row["repeat"]): row for row in rows}
        expected = {(case["prompt_index"], n) for case in cases for n in range(5)}
        if len(records) != len(rows) or set(records) != expected:
            raise ValueError("missing, duplicate or unexpected fixed-prefix records")
        check(
            summary["input_sha256"][mode] == {"summary": sha(condition_path), "records": sha(path)},
            f"{mode} input hashes",
        )
        check(condition == summary["conditions"][mode], f"{mode} included summary")
        check(condition["torch_deterministic_algorithms"] == (mode == "strict"), f"{mode} setting")
        check(
            condition["cublas_workspace_config"] == (":4096:8" if mode == "strict" else None),
            f"{mode} workspace setting",
        )
        variation = Counter()
        varied_cases = canonical_mismatches = prior_mismatches = 0
        margins = []
        for case in cases:
            group = [records[(case["prompt_index"], n)] for n in range(5)]
            ids = case["fixed_token_ids"]
            if any(
                len(row["argmax"]) != len(ids) + 1 or len(row["margins"]) != len(ids) + 1
                for row in group
            ):
                raise ValueError("prediction coverage changed")
            count = 0
            for position in range(len(ids) + 1):
                if len({row["argmax"][position] for row in group}) > 1:
                    variation[str(position)] += 1
                    count += 1
            varied_cases += count > 0
            for row in group:
                canonical_mismatches += sum(
                    a != b for a, b in zip(row["argmax"][:-1], ids, strict=True)
                )
                prior_mismatches += (
                    row["argmax"][case["prior_first_divergence"]]
                    != ids[case["prior_first_divergence"]]
                )
                margins.extend(row["margins"])
        if not all(math.isfinite(value) and value >= 0 for value in margins):
            raise ValueError("invalid top-two gap")
        metrics = {
            "prompts": len(cases),
            "repetitions_per_prompt": 5,
            "records": len(rows),
            "prediction_observations": len(margins),
            "prompts_with_any_argmax_variation": varied_cases,
            "prompt_positions_with_argmax_variation": sum(variation.values()),
            "argmax_variation_by_position": dict(variation),
            "canonical_token_prediction_mismatches": canonical_mismatches,
            "prediction_mismatches_at_prior_first_divergence": prior_mismatches,
            "minimum_top_two_gap": min(margins),
            "median_top_two_gap": statistics.median(margins),
            "exact_top_two_ties": sum(value == 0 for value in margins),
        }
        for name, value in metrics.items():
            check(condition[name] == value, f"{mode} {name}")
        records_by_mode[mode] = records
    positions = Counter()
    affected = set()
    observations = 0
    for key, a in records_by_mode["default"].items():
        b = records_by_mode["strict"][key]
        for position, (x, y) in enumerate(zip(a["argmax"], b["argmax"], strict=True)):
            observations += 1
            if x != y:
                positions[str(position)] += 1
                affected.add(key[0])
    check(summary["paired_prediction_observations"] == observations, "paired observations")
    check(
        summary["default_vs_strict_argmax_disagreements"] == sum(positions.values()),
        "paired disagreements",
    )
    check(
        summary["prompts_with_any_cross_setting_disagreement"] == len(affected), "affected prompts"
    )
    check(summary["disagreements_by_position"] == dict(positions), "paired positions")
    report = {
        "prompts": len(cases),
        "paired_prediction_observations": observations,
        "errors": errors,
        "input_sha256": {"selection": sha(selection_path), "summary": sha(summary_path)},
        "scope": "Recounts saved predictions and gaps; it does not independently replay model inference.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
