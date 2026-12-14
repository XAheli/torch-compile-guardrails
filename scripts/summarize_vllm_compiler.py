#!/usr/bin/env python
"""Summarize compiler and CUDA-graph evidence from one server run."""

import argparse
import collections
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path


def log_timestamp(line, reference):
    match = re.search(r"(?<!\d)(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?", line)
    if not match:
        match = re.search(r"\b[VDIWEF](\d{2})(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?", line)
    if not match:
        return None
    month, day, hour, minute, second = map(int, match.groups()[:5])
    fraction = match.group(6) or ""
    microsecond = int((fraction + "000000")[:6])
    year = datetime.fromtimestamp(reference, UTC).year
    candidates = []
    for candidate_year in (year - 1, year, year + 1):
        try:
            candidates.append(
                datetime(
                    candidate_year, month, day, hour, minute, second, microsecond, tzinfo=UTC
                ).timestamp()
            )
        except ValueError:
            continue
    if not candidates:
        return None
    timestamp = min(candidates, key=lambda value: abs(value - reference))
    return timestamp, 10 ** (-min(len(fraction), 6)) if fraction else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiler-logging-enabled", action="store_true")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--server-clock-offset-seconds", type=float, default=0)
    parser.add_argument("--boundary-tolerance-seconds", type=float, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.boundary_tolerance_seconds < 0:
        parser.error("boundary tolerance must be nonnegative")
    window = None
    if args.summary:
        summary = json.loads(args.summary.read_text())
        start = summary["measurement_start_unix_s"] + args.server_clock_offset_seconds
        window = (start, start + summary["measurement_seconds"])

    def within(stamp):
        if stamp is None or window is None:
            return False
        timestamp, precision = stamp
        return (
            timestamp + precision >= window[0] - args.boundary_tolerance_seconds
            and timestamp < window[1] + args.boundary_tolerance_seconds
        )

    log = args.log.read_text(errors="replace")
    graph = args.graph.read_text(errors="replace") if args.graph else ""
    lines = log.splitlines()
    break_lines = [line for line in lines if re.search(r"graph break", line, re.I)]
    recompile_lines = [
        line for line in lines if re.search(r"recompiling function|recompile triggered", line, re.I)
    ]
    jit_lines = [line for line in lines if "JIT compilation during inference" in line]
    markers = [
        index for index, line in enumerate(lines) if '"event": "guardrail_engine_ready"' in line
    ]
    after_ready = lines[markers[-1] + 1 :] if markers else None
    graph_lines = graph.splitlines()
    cudagraph_dispatch = collections.Counter()
    window_dispatch = collections.Counter()
    in_cudagraph_table = False
    saw_dispatch = False
    table_time = last_timestamp = None
    last_timestamp_line = -100
    for index, line in enumerate(lines):
        stamp = log_timestamp(line, window[0]) if window else None
        if stamp is not None:
            last_timestamp, last_timestamp_line = stamp, index
        if "**CUDAGraph Stats:**" in line:
            in_cudagraph_table, saw_dispatch = True, False
            table_time = last_timestamp if index - last_timestamp_line <= 10 else None
            continue
        if not in_cudagraph_table:
            continue
        match = re.search(
            r"\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*([\w.]+)\s*\|\s*(\d+)\s*\|",
            line,
        )
        if match:
            cudagraph_dispatch[match.group(1)] += int(match.group(2))
            if within(table_time):
                window_dispatch[match.group(1)] += int(match.group(2))
            saw_dispatch = True
        elif saw_dispatch and not line.lstrip().startswith("|"):
            in_cudagraph_table = False
    scorer_lines = [
        {"line": index + 1, "text": line.strip()[:500]}
        for index, line in enumerate(graph_lines)
        if "torch_compile_guardrails/scoring/mlp.py" in line or "torch.sigmoid(" in line
    ]
    result = {
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "log_sha256": hashlib.sha256(args.log.read_bytes()).hexdigest(),
        "compiler_logging_enabled": args.compiler_logging_enabled,
        "graph_break_log_lines": break_lines,
        "recompile_log_lines": recompile_lines,
        "runtime_kernel_jit_log_lines": jit_lines,
        "ready_markers": len(markers),
        "graph_break_log_lines_after_ready": [
            line for line in after_ready if re.search(r"graph break", line, re.I)
        ]
        if after_ready is not None
        else None,
        "recompile_log_lines_after_ready": [
            line
            for line in after_ready
            if re.search(r"recompiling function|recompile triggered", line, re.I)
        ]
        if after_ready is not None
        else None,
        "runtime_kernel_jit_log_lines_after_ready": [
            line for line in after_ready if "JIT compilation during inference" in line
        ]
        if after_ready is not None
        else None,
        "compile_seconds": [
            float(value) for value in re.findall(r"torch\.compile took ([0-9.]+) s", log)
        ],
        "capture_seconds_and_gib": [
            [int(seconds), float(gib)]
            for seconds, gib in re.findall(
                r"Graph capturing finished in (\d+) secs, took ([0-9.]+) GiB", log
            )
        ],
        "compiled_artifact_counts": [
            int(value)
            for value in re.findall(r"collected artifacts: \d+ entries, (\d+) artifacts", log)
        ],
        "logged_preemptions_by_interval": [
            int(value) for value in re.findall(r"Preemptions: (\d+)", log)
        ],
        "logged_prefix_hit_percent": [
            float(value)
            for value in re.findall(r"(?<!External )Prefix cache hit rate: ([0-9.]+)%", log)
        ],
        "logged_cudagraph_dispatch_counts": dict(cudagraph_dispatch),
        "note": "Ready markers use log order; buffered worker output and missing log events limit attribution. Dispatch modes do not by themselves prove replay.",
        "graph_sha256": hashlib.sha256(args.graph.read_bytes()).hexdigest() if args.graph else None,
        "planned_graph_submodules": sum("class submod_" in line for line in graph_lines),
        "score_operator_mentions": {
            name: sum(name in line for line in graph_lines)
            for name in (
                "opaque_activation_score",
                "triton_activation_score",
                "external_cuda_activation_score",
                "strided_cuda_activation_score",
            )
        },
        "scorer_graph_lines": scorer_lines,
    }
    if window:
        groups = {
            "graph_break": break_lines,
            "recompile": recompile_lines,
            "runtime_kernel_jit": jit_lines,
        }
        result["arrival_window"] = {
            "server_start_unix_s": window[0],
            "server_end_unix_s": window[1],
            "summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest(),
            "server_clock_offset_seconds": args.server_clock_offset_seconds,
            "boundary_tolerance_seconds": args.boundary_tolerance_seconds,
            "matched_log_lines": {
                name: [line for line in values if within(log_timestamp(line, window[0]))]
                for name, values in groups.items()
            },
            "untimed_log_lines": {
                name: [line for line in values if log_timestamp(line, window[0]) is None]
                for name, values in groups.items()
            },
            "dispatch_in_tables_logged_during_window": dict(window_dispatch),
            "note": "Log timestamps are interpreted as UTC; buffering and interval aggregation limit window attribution.",
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
