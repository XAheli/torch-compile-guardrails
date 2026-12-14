#!/usr/bin/env python
"""Report tested SLO rates and measured client-side backlog trends."""

import argparse
import bisect
import json
import statistics
from pathlib import Path


def backlog_trace(rows, duration, interval):
    scheduled = sorted(row["scheduled_s"] for row in rows)
    sent = sorted(row["send_s"] for row in rows)
    completed = sorted(row["send_s"] + row["completion_ms"] / 1000 for row in rows)
    times = [i * interval for i in range(int(duration // interval) + 1)]
    if not times or times[-1] != duration:
        times.append(duration)
    trace = [
        {
            "time_s": point,
            "in_flight": bisect.bisect_right(sent, point) - bisect.bisect_right(completed, point),
            "scheduled_not_sent": bisect.bisect_right(scheduled, point)
            - bisect.bisect_right(sent, point),
            "pending_total": bisect.bisect_right(scheduled, point)
            - bisect.bisect_right(completed, point),
        }
        for point in times
    ]
    tail = trace[len(trace) // 2 :]
    if len(tail) < 2:
        return trace, None
    mean_time = statistics.mean(row["time_s"] for row in tail)
    mean_pending = statistics.mean(row["pending_total"] for row in tail)
    denominator = sum((row["time_s"] - mean_time) ** 2 for row in tail)
    slope = (
        sum((row["time_s"] - mean_time) * (row["pending_total"] - mean_pending) for row in tail)
        / denominator
    )
    return trace, slope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--required-slo-fraction", type=float, default=0.95)
    parser.add_argument("--maximum-error-fraction", type=float, default=0.001)
    parser.add_argument("--minimum-sessions", type=int, default=5)
    parser.add_argument("--backlog-interval", type=float, default=10)
    parser.add_argument("--max-backlog-growth-per-second", type=float, default=0.05)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if (
        not 0 <= args.required_slo_fraction <= 1
        or not 0 <= args.maximum_error_fraction <= 1
        or args.minimum_sessions < 1
        or args.backlog_interval <= 0
        or args.max_backlog_growth_per_second < 0
    ):
        parser.error("invalid SLO, session, or backlog configuration")
    groups = {}
    identity = None
    for path in args.summaries:
        summary = json.loads(path.read_text())
        if not summary["all_allow"] or summary.get("inject_block_rate", 0):
            raise ValueError("capacity estimation requires all-allow runs without injected blocks")
        current = (
            summary["workload_sha256"],
            summary["driver_sha256"],
            summary["server"]["mode"],
            summary["server"]["model_revision"],
            tuple(
                summary["server"].get(key)
                for key in (
                    "model_id",
                    "probe_kind",
                    "probe_sha256",
                    "score_layer",
                    "head_backend",
                    "head_execution",
                    "packed_copy",
                    "select_rows",
                )
            ),
            json.dumps(summary["server"]["source_sha256"], sort_keys=True),
            json.dumps(summary["server"]["config"], sort_keys=True),
            summary["server"]["torch"],
            summary["server"]["vllm"],
            tuple(summary["server"].get("file_descriptor_limits", [])),
            summary["server"].get("stats_interval_seconds"),
            summary["client_host"],
            summary.get("client_keepalive_seconds", 15),
            summary.get("client_fd_soft_limit"),
            summary["natural_eos"],
            summary["buffer_tokens"],
            summary["threshold"],
            summary["force_token_id"],
            summary["measurement_seconds"],
        )
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("summaries do not describe the same deployment and workload")
        rows = [
            json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()
        ]
        if len(rows) != summary["scheduled_requests"] or not rows:
            raise ValueError("missing request records")
        errors = sum(
            row["outcome"] not in ("length", "stop", "eos", "stop_string", "block") for row in rows
        )
        trace, slope = backlog_trace(rows, summary["measurement_seconds"], args.backlog_interval)
        groups.setdefault(summary["configured_rate"], []).append(
            {
                "summary": str(path),
                "seed": summary["seed"],
                "requests": len(rows),
                "slo_fraction": summary["slo_allowed_completions"] / len(rows),
                "nonpolicy_error_fraction": errors / len(rows),
                "backlog_trace": trace,
                "pending_slope_per_second_in_second_half": slope,
            }
        )
    rate_results = []
    for rate, sessions in sorted(groups.items()):
        if len({row["seed"] for row in sessions}) != len(sessions):
            raise ValueError(f"duplicate session seeds at rate {rate:g}")
        enough = len(sessions) >= args.minimum_sessions
        passes = enough and all(
            row["slo_fraction"] >= args.required_slo_fraction
            and row["nonpolicy_error_fraction"] <= args.maximum_error_fraction
            and row["pending_slope_per_second_in_second_half"] is not None
            and row["pending_slope_per_second_in_second_half"] <= args.max_backlog_growth_per_second
            for row in sessions
        )
        rate_results.append({"offered_rate": rate, "sessions": sessions, "passes_slo": passes})
    passed = [row["offered_rate"] for row in rate_results if row["passes_slo"]]
    report = {
        "highest_tested_rate_passing_slo": max(passed) if passed else None,
        "max_pending_growth_per_second": args.max_backlog_growth_per_second,
        "rates": rate_results,
        "note": "The rule combines the chosen SLO, error fraction and pending-growth limit. "
        "It is not a capacity bound; inspect traces and run longer near the boundary.",
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"highest_tested_rate_passing_slo": report["highest_tested_rate_passing_slo"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
