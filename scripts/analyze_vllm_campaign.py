#!/usr/bin/env python
"""Recount runs and compare matched sessions in a copied campaign directory."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--baseline", default="stock")
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sessions", type=int)
    parser.add_argument("--expected-rates", type=float, nargs="+")
    parser.add_argument("--slo-sensitivity", action="store_true")
    parser.add_argument("--resources", action="store_true")
    parser.add_argument("--compiler", action="store_true")
    parser.add_argument("--compiler-logging-enabled", action="store_true")
    parser.add_argument("--require-idle-at-start", action="store_true")
    parser.add_argument("--server-clock-offset-seconds", type=float, default=0)
    parser.add_argument("--block-seconds", type=float)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    script_dir = Path(__file__).parent
    runs = {}
    for directory in args.campaign.iterdir():
        match = re.fullmatch(r"session-(\d+)-(.+)", directory.name)
        if not directory.is_dir() or not match:
            continue
        session, condition = int(match.group(1)), match.group(2)
        for summary in directory.glob("rate-*/summary.json"):
            rate = float(summary.parent.name.removeprefix("rate-"))
            runs[session, condition, rate] = summary
    if not runs:
        raise ValueError("no completed rate summaries")
    if args.expected_sessions is not None or args.expected_rates is not None:
        sessions = (
            set(range(args.expected_sessions))
            if args.expected_sessions is not None
            else {key[0] for key in runs}
        )
        rates = (
            set(args.expected_rates)
            if args.expected_rates is not None
            else {key[2] for key in runs}
        )
        expected = {
            (session, name, rate)
            for session in sessions
            for name in (args.baseline, *args.candidate)
            for rate in rates
        }
        if set(runs) != expected:
            raise ValueError(
                f"campaign matrix differs: missing={sorted(expected - set(runs))}, "
                f"unexpected={sorted(set(runs) - expected)}"
            )

    def digest(path):
        result = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()

    tool_names = (
        "analyze_vllm_campaign.py",
        "recount_vllm_run.py",
        "compare_vllm_runs.py",
        "bootstrap_vllm_latency.py",
        "analyze_vllm_slo_sensitivity.py",
        "summarize_vllm_resources.py",
        "summarize_vllm_compiler.py",
        "estimate_vllm_capacity.py",
    )
    manifest = {
        "arguments": vars(args),
        "tools_sha256": {name: digest(script_dir / name) for name in tool_names},
        "inputs": {
            f"session-{session}-{condition}-rate-{rate:g}": {
                "summary_sha256": digest(summary),
                "requests_sha256": digest(summary.parent / "requests.jsonl"),
            }
            for (session, condition, rate), summary in sorted(runs.items())
        },
    }
    (args.output / "analysis-manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    recount_dir = args.output / "recounts"
    recount_dir.mkdir()
    for (session, condition, rate), summary in sorted(runs.items()):
        if args.require_idle_at_start:
            metadata = json.loads(summary.read_text())
            if metadata["server"].get("unfinished_requests") != 0:
                raise ValueError(f"engine was not idle at measurement start: {summary}")
        subprocess.run(
            [
                sys.executable,
                str(script_dir / "recount_vllm_run.py"),
                str(summary.parent),
                "--output",
                str(recount_dir / f"session-{session}-{condition}-rate-{rate:g}.json"),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        stem = f"session-{session}-{condition}-rate-{rate:g}"
        if args.slo_sensitivity:
            directory = args.output / "slo-sensitivity"
            directory.mkdir(exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    str(script_dir / "analyze_vllm_slo_sensitivity.py"),
                    "--summary",
                    str(summary),
                    "--output",
                    str(directory / f"{stem}.json"),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        if args.resources:
            directory = args.output / "resources"
            directory.mkdir(exist_ok=True)
            for kind, samples, offset in (
                (
                    "server",
                    summary.parent.parent / "resources.jsonl",
                    args.server_clock_offset_seconds,
                ),
                ("client", summary.parent / "client-resources.jsonl", 0),
            ):
                if samples.exists():
                    subprocess.run(
                        [
                            sys.executable,
                            str(script_dir / "summarize_vllm_resources.py"),
                            str(samples),
                            "--summary",
                            str(summary),
                            "--clock-offset-seconds",
                            str(offset),
                            "--output",
                            str(directory / f"{stem}-{kind}.json"),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
        if args.compiler:
            directory = args.output / "compiler"
            directory.mkdir(exist_ok=True)
            server_log = summary.parent.parent / "server.log"
            if not server_log.is_file():
                raise ValueError(f"missing compiler log: {server_log}")
            command = [
                sys.executable,
                str(script_dir / "summarize_vllm_compiler.py"),
                "--log",
                str(server_log),
                "--summary",
                str(summary),
                "--server-clock-offset-seconds",
                str(args.server_clock_offset_seconds),
                "--output",
                str(directory / f"{stem}.json"),
            ]
            graph = summary.parent.parent / "computation_graph.py"
            if graph.is_file():
                command += ["--graph", str(graph)]
            if args.compiler_logging_enabled:
                command.append("--compiler-logging-enabled")
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    comparisons = []
    for condition in args.candidate:
        for rate in sorted({key[2] for key in runs}):
            sessions = sorted(
                session
                for session, name, value in runs
                if name == args.baseline and value == rate and (session, condition, rate) in runs
            )
            if not sessions:
                continue
            path = args.output / f"{args.baseline}-vs-{condition}-rate-{rate:g}.json"
            command = [
                sys.executable,
                str(script_dir / "compare_vllm_runs.py"),
                "--baseline",
                *(str(runs[session, args.baseline, rate]) for session in sessions),
                "--candidate",
                *(str(runs[session, condition, rate]) for session in sessions),
                "--output",
                str(path),
            ]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            if args.block_seconds is not None:
                directory = args.output / "block-bootstrap"
                directory.mkdir(exist_ok=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(script_dir / "bootstrap_vllm_latency.py"),
                        "--baseline",
                        *(str(runs[session, args.baseline, rate]) for session in sessions),
                        "--candidate",
                        *(str(runs[session, condition, rate]) for session in sessions),
                        "--block-seconds",
                        str(args.block_seconds),
                        "--repetitions",
                        str(args.bootstrap_repetitions),
                        "--output",
                        str(directory / f"{args.baseline}-vs-{condition}-rate-{rate:g}.json"),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            result = json.loads(path.read_text())
            row = {
                "baseline": args.baseline,
                "candidate": condition,
                "rate": rate,
                "sessions": len(sessions),
            }
            for name in (
                "first_text_p50_ms",
                "first_text_p95_ms",
                "completion_p50_ms",
                "completion_p95_ms",
                "slo_goodput",
            ):
                entry = result["comparisons"].get(name, {})
                row[name + "_difference"] = entry.get("median_paired_session_difference")
            row["matched_token_hashes"] = result["approved_token_hashes"]["matched"]
            row["token_hash_pairs"] = result["approved_token_hashes"]["pairs"]
            comparisons.append(row)
    if comparisons:
        with (args.output / "comparisons.csv").open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=comparisons[0].keys())
            writer.writeheader()
            writer.writerows(comparisons)
    if args.capacity:
        directory = args.output / "capacity"
        directory.mkdir(exist_ok=True)
        for condition in (args.baseline, *args.candidate):
            paths = [str(path) for (_, name, _), path in sorted(runs.items()) if name == condition]
            subprocess.run(
                [
                    sys.executable,
                    str(script_dir / "estimate_vllm_capacity.py"),
                    "--summaries",
                    *paths,
                    "--output",
                    str(directory / f"{condition}.json"),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
    print(json.dumps({"runs_recounted": len(runs), "comparisons": len(comparisons)}, indent=2))


if __name__ == "__main__":
    main()
