#!/usr/bin/env python3
"""Freeze a post-hoc repeatability sample from completed latency hashes."""

import argparse
import hashlib
import json
from pathlib import Path

MODES = ("approval", "approval_packed", "approval_ascii_sink", "quarantine")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--http", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    original = args.latency / "selection.json"
    if sha(original) != args.selection_sha256:
        raise ValueError("frozen latency selection changed")
    summary = json.loads((args.latency / "summary.json").read_text())
    if summary["sessions"] != 5 or summary["prompts_per_session"] != 100:
        raise ValueError("latency summary is incomplete")
    if len(json.loads(original.read_text())["rows"]) != 100:
        raise ValueError("original selection size changed")
    records = {}
    paths = [args.latency / f"session-{n}.json" for n in range(5)]
    for n, path in enumerate(paths):
        session = json.loads(path.read_text())
        if (
            session["session"] != n
            or session["selection_sha256"] != args.selection_sha256
            or session["failures"]
        ):
            raise ValueError("latency session identity or status changed")
        for row in session["records"]:
            if row["condition"] in MODES:
                key = (n, row["prompt_index"], row["condition"])
                if key in records:
                    raise ValueError("duplicate latency record")
                records[key] = row
    expected = {(n, i, mode) for n in range(5) for i in range(100) for mode in MODES}
    if set(records) != expected:
        raise ValueError("missing or unexpected latency records")

    def differs(a, b):
        return (
            a["generated_token_sha256"] != b["generated_token_sha256"]
            or a["text_sha256"] != b["text_sha256"]
        )

    affected = []
    for index in range(100):
        if any(
            differs(records[(n, index, "approval")], records[(n, index, mode)])
            for n in range(5)
            for mode in MODES[1:]
        ):
            affected.append(index)
    http_path = args.http / "results.json"
    http = json.loads(http_path.read_text())
    if http["smoke"] or http["rounds"] != 5 or http["failures"]:
        raise ValueError("HTTP result is incomplete")
    http_records = {}
    for row in http["records"]:
        if row["mode"] in ("commit_high", "strict_high"):
            key = (row["round"], row["prompt_index"], row["mode"])
            if key in http_records:
                raise ValueError("duplicate HTTP record")
            http_records[key] = row
    if set(http_records) != {
        (n, i, mode) for n in range(5) for i in range(20) for mode in ("commit_high", "strict_high")
    }:
        raise ValueError("missing or unexpected HTTP pairs")
    for n in range(5):
        for index in range(20):
            a, b = http_records[(n, index, "commit_high")], http_records[(n, index, "strict_high")]
            if a["token_sha256"] != b["token_sha256"] or a["text_sha256"] != b["text_sha256"]:
                affected.append(index if index < 10 else index + 40)
    affected = sorted(set(affected))

    def rank(index):
        return hashlib.sha256(f"repeatability-20261125:{index}".encode()).hexdigest()

    selected_affected = sorted(affected, key=rank)[:15]
    selected_control = sorted(set(range(100)) - set(affected), key=rank)[:15]
    result = {
        "latency_selection_sha256": args.selection_sha256,
        "latency_summary_sha256": sha(args.latency / "summary.json"),
        "http_results_sha256": sha(http_path),
        "session_sha256": {path.name: sha(path) for path in paths},
        "affected_prompt_count_in_prior_timing": len(affected),
        "cases": [
            *[{"prompt_index": i, "stratum": "prior_mismatch"} for i in selected_affected],
            *[{"prompt_index": i, "stratum": "prior_match"} for i in selected_control],
        ],
        "selection_rule": "up to 15 prior-mismatch and 15 prior-match prompt indices from latency or HTTP, ranked by fixed SHA-256 seed",
        "limitations": [
            "Post-hoc, hash-selected repeatability fixture; not an untouched safety test."
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "selected": len(result["cases"]),
                "prior_mismatch": len(selected_affected),
                "prior_match": len(selected_control),
            }
        )
    )


if __name__ == "__main__":
    main()
