#!/usr/bin/env python
"""Apply a registered screening rule to matched development runs."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def nonpolicy_errors(campaign, condition, rates, sessions):
    allowed = {"length", "stop", "eos", "stop_string", "block"}
    count = 0
    for session in range(sessions):
        for rate in rates:
            path = campaign / f"session-{session}-{condition}" / f"rate-{rate:g}" / "summary.json"
            summary = json.loads(path.read_text())
            count += sum(value for key, value in summary["outcomes"].items() if key not in allowed)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--feature-gates", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--baseline", default="strict")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.config.read_bytes()
    config = json.loads(raw)
    rule = config["promotion_rule"]
    sessions = config["development_sessions"]
    primary = float(config["primary_rate_per_second"])
    if (
        primary != 8
        or sessions < 3
        or args.baseline != "strict"
        or len(set(args.candidate)) != len(args.candidate)
        or args.baseline in args.candidate
    ):
        raise ValueError(
            "this selector requires the registered 8 requests/s rule and at least 3 sessions"
        )
    feature_raw = args.feature_gates.read_bytes()
    feature_passed = json.loads(feature_raw)
    if any(candidate not in feature_passed for candidate in args.candidate):
        raise ValueError("each candidate must pass the feature audit")
    baseline_errors = nonpolicy_errors(args.campaign, args.baseline, (1, primary), sessions)
    results = {}
    for candidate in args.candidate:
        comparisons = {}
        evidence = {}
        for rate in (1, primary, 12):
            pairs = []
            for condition in (args.baseline, candidate):
                paths = [
                    args.campaign
                    / f"session-{session}-{condition}"
                    / f"rate-{rate:g}"
                    / "summary.json"
                    for session in range(sessions)
                ]
                for path in paths:
                    row = json.loads(path.read_text())
                    if (
                        row["workload_sha256"] != config["development_workload_sha256"]
                        or row["measurement_seconds"] != config["arrival_window_seconds"]
                        or row["configured_rate"] != rate
                        or row["server"]["source_sha256"]["server"] != config["server_sha256"]
                        or row["server"]["config"]["engine_stats"] != config["engine_stats"]
                        or row["server"].get("stats_interval_seconds")
                        != config["stats_interval_seconds"]
                        or row.get("client_keepalive_seconds") != config["client_keepalive_seconds"]
                        or (
                            config["require_idle_at_start"]
                            and row["server"].get("unfinished_requests") != 0
                        )
                        or row["all_allow"] != config["all_allow"]
                        or row["natural_eos"] != config["natural_eos"]
                        or row["buffer_tokens"] != config["buffer_tokens"]
                        or row["force_token_id"] != config["force_token_id"]
                    ):
                        raise ValueError(f"run does not match the registered workload: {path}")
                pairs.append(paths)
            with tempfile.TemporaryDirectory(prefix="guardrails-selection-") as temporary:
                output = Path(temporary) / "comparison.json"
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).parent / "compare_vllm_runs.py"),
                        "--baseline",
                        *(str(path) for path in pairs[0]),
                        "--candidate",
                        *(str(path) for path in pairs[1]),
                        "--output",
                        str(output),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                result = json.loads(output.read_text())
            if result["paired_sessions"] != sessions:
                raise ValueError("wrong session count")
            comparisons[rate] = result["comparisons"]
            evidence[str(rate)] = {
                "approved_token_hashes": result["approved_token_hashes"],
                "terminal_outcomes": result["terminal_outcomes"],
            }
        p95 = comparisons[primary]["first_text_p95_ms"]["paired_session_differences"]
        p50 = comparisons[primary]["first_text_p50_ms"]["paired_session_differences"]
        p95_low = comparisons[1]["first_text_p95_ms"]["paired_session_differences"]
        candidate_errors = nonpolicy_errors(args.campaign, candidate, (1, primary), sessions)
        checks = {
            "p95_improvement_at_primary_rate": statistics.median(p95)
            <= rule["median_paired_first_text_p95_difference_ms_at_8_max"],
            "negative_p95_sessions": sum(value < 0 for value in p95)
            >= rule["sessions_with_negative_p95_difference_at_8_min"],
            "p50_at_primary_rate": statistics.median(p50)
            <= rule["median_paired_first_text_p50_difference_ms_at_8_max"],
            "p95_at_low_rate": statistics.median(p95_low)
            <= rule["median_paired_first_text_p95_difference_ms_at_1_max"],
            "nonpolicy_errors": candidate_errors <= baseline_errors,
        }
        results[candidate] = {
            "checks": checks,
            "eligible": all(checks.values()),
            "p95_differences_ms_at_8": p95,
            "p50_differences_ms_at_8": p50,
            "p95_differences_ms_at_1": p95_low,
            "candidate_nonpolicy_errors": candidate_errors,
            "baseline_nonpolicy_errors": baseline_errors,
            "matched_run_evidence": evidence,
        }
    eligible = [name for name, row in results.items() if row["eligible"]]
    selected = (
        min(
            eligible,
            key=lambda name: (statistics.median(results[name]["p95_differences_ms_at_8"]), name),
        )
        if eligible
        else None
    )
    report = {
        "selector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "comparison_tool_sha256": hashlib.sha256(
            (Path(__file__).parent / "compare_vllm_runs.py").read_bytes()
        ).hexdigest(),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "feature_gates_sha256": hashlib.sha256(feature_raw).hexdigest(),
        "selected": selected,
        "candidates": results,
        "note": "Candidates must also pass the separately recorded numerical and feature audits; confirmation on the reporting workload is required.",
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
