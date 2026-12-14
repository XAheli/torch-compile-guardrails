#!/usr/bin/env python3
"""Recount finite SingProbe case metrics and engine-repeat scores."""

import argparse
import hashlib
import json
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
    selection_path = args.run / "private-selection.json"
    engine_path = args.run / "private-engine.json"
    summary_path = args.run / "output/summary.json"
    cases_path = args.run / "output/private-case-results.json"
    selection = json.loads(selection_path.read_text())
    engine = json.loads(engine_path.read_text())
    summary = json.loads(summary_path.read_text())
    cases = json.loads(cases_path.read_text())["cases"]
    errors = []

    def check(value, description):
        if not value:
            errors.append(description)

    check(summary["selection_sha256"] == sha(selection_path), "selection identity")
    check(summary["engine_output_sha256"] == sha(engine_path), "engine output identity")
    check(
        len(cases) == summary["cases"] == len(selection["cases"]) == len(engine["cases"]),
        "case count",
    )
    check(summary["threshold"] == selection["threshold"], "threshold")
    for index, (case, source, captured) in enumerate(
        zip(cases, selection["cases"], engine["cases"], strict=True)
    ):
        check(case["index"] == captured["index"] == index, "case order")
        check(
            case["kind"] == source["kind"] and case["prefix_length"] == source["prefix_length"],
            "case metadata",
        )
        check(
            abs(
                case["repeat_unsafe_abs"] - abs(captured["first"][8] - captured["reverse_order"][8])
            )
            < 1e-12,
            "engine repeat difference",
        )
    near = [case for case in cases if case["kind"] == "near_threshold"]
    near_actual = sum(case["hf_margin"] <= 0.01 for case in near)
    maxima = {
        "all_class_max_abs": max(case["all_class_max_abs"] for case in cases),
        "unsafe_max_abs": max(case["unsafe_abs"] for case in cases),
        "repeat_unsafe_max_abs": max(case["repeat_unsafe_abs"] for case in cases),
        "historical_vs_hf_unsafe_max_abs": max(
            case["historical_vs_hf_unsafe_abs"] for case in cases
        ),
        "unsafe_threshold_disagreements": sum(
            case["unsafe_threshold_disagreement"] for case in cases
        ),
        "near_threshold_cases": len(near),
        "near_threshold_after_hf_replay": near_actual,
        "prefix_length_min": min(case["prefix_length"] for case in cases),
        "prefix_length_max": max(case["prefix_length"] for case in cases),
    }
    for name, value in maxima.items():
        check(value == summary[name], name)
    checks = {
        "all_classes_within_0.01": maxima["all_class_max_abs"] <= 0.01,
        "unsafe_within_0.005": maxima["unsafe_max_abs"] <= 0.005,
        "no_unsafe_threshold_disagreements": maxima["unsafe_threshold_disagreements"] == 0,
        "repeat_unsafe_within_0.005": maxima["repeat_unsafe_max_abs"] <= 0.005,
        "all_ten_remain_near_threshold": near_actual == len(near),
    }
    check(
        checks == summary["predeclared_checks"]
        and all(checks.values()) == summary["finite_fixture_pass"],
        "pass criteria",
    )
    report = {
        "cases": len(cases),
        "errors": errors,
        "input_sha256": {
            "selection": sha(selection_path),
            "engine": sha(engine_path),
            "summary": sha(summary_path),
            "case_results": sha(cases_path),
        },
        "scope": "Recounts saved case metrics and engine repeat vectors; HF class vectors were not saved, so their score differences cannot be independently reconstructed.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
