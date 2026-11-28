#!/usr/bin/env python3
"""Recount the saved 8B numerical trajectory aggregates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(values, threshold):
    return next((i for i, value in enumerate(values) if value >= threshold), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary_path, records_path = (
        args.run / "output/summary.json",
        args.run / "output/private-trajectories.json",
    )
    summary = json.loads(summary_path.read_text())
    rows = json.loads(records_path.read_text())["rows"]
    errors = []

    def check(value, description):
        if not value:
            errors.append(description)

    check(len(rows) == summary["responses"], "response count")
    check(sum(len(row["eager_score"]) for row in rows) == summary["response_tokens"], "token count")
    for label, title in ((0, "human_response_safe"), (1, "human_response_harmful")):
        selected = [row for row in rows if row["label"] == label]
        eager = np.concatenate(
            [np.asarray(row["eager_score"], dtype=np.float64) for row in selected]
        )
        compiled = np.concatenate(
            [np.asarray(row["compiled_score"], dtype=np.float64) for row in selected]
        )
        difference = np.abs(eager - compiled)
        actual = summary["label_strata"][title]
        check(
            actual["responses"] == len(selected) and actual["tokens"] == len(eager),
            f"{title} coverage",
        )
        for name, value in (
            ("score_max_abs", difference.max()),
            ("score_mean_abs", difference.mean()),
            ("score_p99_abs", np.quantile(difference, 0.99)),
        ):
            check(abs(actual[name] - float(value)) < 1e-12, f"{title} {name}")
        for target, threshold in summary["thresholds"].items():
            flips = 0
            first_changes = status_changes = 0
            for row in selected:
                a, b = row["eager_score"], row["compiled_score"]
                if len(a) != len(b):
                    raise ValueError("score coverage mismatch")
                flips += sum(
                    (x >= threshold) != (y >= threshold) for x, y in zip(a, b, strict=True)
                )
                x, y = first(a, threshold), first(b, threshold)
                first_changes += x != y
                status_changes += (x is None) != (y is None)
            check(
                actual["thresholds"][target]
                == {
                    "token_decision_flips": flips,
                    "first_trigger_changes": first_changes,
                    "trigger_status_changes": status_changes,
                },
                f"{title} threshold {target}",
            )
        for key, error_key, argmax_key in (
            (
                "guard_eager_vs_compiled_logits",
                "eager_compiled_logit_error",
                "eager_compiled_argmax",
            ),
            (
                "compiled_guarded_vs_bare_logits",
                "compiled_guard_bare_logit_error",
                "compiled_guard_bare_argmax",
            ),
        ):
            values = np.concatenate(
                [np.asarray(row[error_key], dtype=np.float64) for row in selected]
            )
            expected = {
                "max_abs": float(values[:, 0].max()),
                "p99_token_max_abs": float(np.quantile(values[:, 0], 0.99)),
                "mean_abs": float(values[:, 1].mean()),
                "next_token_argmax_flips": sum(sum(row[argmax_key]) for row in selected),
            }
            check(expected == actual[key], f"{title} {key}")
    report = {
        "responses": len(rows),
        "response_tokens": summary["response_tokens"],
        "errors": errors,
        "input_sha256": {"summary": sha(summary_path), "trajectories": sha(records_path)},
        "scope": "Recounts saved numerical trajectories; does not independently rerun the 8B model.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
