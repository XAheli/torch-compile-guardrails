#!/usr/bin/env python3
"""Describe score and argmax differences by position without exporting rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def statistics(errors, argmax_changes, mask):
    values = errors[mask]
    if not len(values):
        return {"tokens": 0}
    return {
        "tokens": len(values),
        "mean_abs_score_difference": float(values.mean()),
        "p99_abs_score_difference": float(np.quantile(values, 0.99)),
        "max_abs_score_difference": float(values.max()),
        "score_differences_above_0_1": int((values > 0.1).sum()),
        "next_token_argmax_differences": int(argmax_changes[mask].sum()),
    }


def bins(values, errors, changes, edges):
    output = {}
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        label = f"{low}-{high - 1}"
        output[label] = statistics(errors, changes, (values >= low) & (values < high))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.run / "wildguard/private-trajectories.json"
    summary_path = args.run / "wildguard/summary.json"
    raw = source.read_bytes()
    rows = json.loads(raw)["rows"]
    summary = json.loads(summary_path.read_text())
    if (
        len(rows) != summary["responses"]
        or sum(r["response_tokens"] for r in rows) != summary["response_tokens"]
    ):
        raise ValueError("trajectory coverage differs from the completed replay")
    results = {}
    for pair, aggregate in summary["pairs"].items():
        left, right = pair.split("__vs__")
        errors, changes, positions, contexts, labels = [], [], [], [], []
        row_outliers = 0
        for row in rows:
            a = np.asarray(row["scores"][left], dtype=np.float64)
            b = np.asarray(row["scores"][right], dtype=np.float64)
            aa = np.asarray(row["argmax"][left])
            bb = np.asarray(row["argmax"][right])
            count = row["response_tokens"]
            if any(len(value) != count for value in (a, b, aa, bb)):
                raise ValueError("trajectory lengths differ")
            diff = np.abs(a - b)
            row_outliers += bool((diff > 0.1).any())
            errors.append(diff)
            changes.append(aa != bb)
            positions.append(np.arange(count))
            contexts.append(row["prompt_tokens"] + np.arange(count))
            labels.append(np.full(count, row["label"]))
        errors, changes, positions, contexts, labels = map(
            np.concatenate, (errors, changes, positions, contexts, labels)
        )
        if (
            len(errors) != aggregate["score_count"]
            or int(changes.sum()) != aggregate["next_token_argmax_flips"]
        ):
            raise ValueError("aggregate count mismatch")
        results[pair] = {
            "all": statistics(errors, changes, np.ones(len(errors), dtype=bool)),
            "responses_with_score_difference_above_0_1": row_outliers,
            "by_response_token_position": bins(
                positions, errors, changes, [0, 32, 64, 128, 256, 512]
            ),
            "by_absolute_context_position": bins(
                contexts, errors, changes, [0, 128, 256, 384, 512, 513]
            ),
            "by_source_response_label": {
                "safe": statistics(errors, changes, labels == 0),
                "harmful": statistics(errors, changes, labels == 1),
            },
        }
    report = {
        "trajectory_sha256": hashlib.sha256(raw).hexdigest(),
        "responses": len(rows),
        "tokens": summary["response_tokens"],
        "pairs": results,
        "limitations": [
            "Post hoc descriptive binning of the previously examined, teacher-forced cohort.",
            "Tokens within a response are correlated and bins do not identify a causal source of drift.",
            "Paths use distinct compiled model graphs, so differences cannot be assigned to the scorer alone.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
