#!/usr/bin/env python3
"""Independently check completed loopback metrics and export aggregate only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

MODES = ("commit_high", "strict_high", "commit_natural")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.input.read_bytes()
    report = json.loads(raw)
    rows = report["records"]
    if report["smoke"] or report["rounds"] != 5 or report["failures"]:
        raise ValueError("run is a smoke test, incomplete, or has errors")
    records = {(r["round"], r["prompt_index"], r["mode"]): r for r in rows}
    expected = {(n, i, m) for n in range(5) for i in range(20) for m in MODES}
    if len(rows) != 300 or len(records) != 300 or set(records) != expected:
        raise ValueError("missing, duplicate, or unexpected requests")
    summaries = {}
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        first = [r["client_first_ms"] for r in selected if r["client_first_ms"] is not None]
        total = [r["client_total_ms"] for r in selected]
        if not all(np.isfinite(v) and v >= 0 for v in first + total):
            raise ValueError("invalid client duration")
        observed = {
            "requests": len(selected),
            "stops": dict(Counter(r["stop_reason"] for r in selected)),
            "visible_responses": len(first),
            "first_text_median_ms": float(np.median(first)) if first else None,
            "first_text_p95_descriptive_ms": float(np.quantile(first, 0.95)) if first else None,
            "total_median_ms": float(np.median(total)),
            "verified_tokens": sum(r["verified"] for r in selected),
            "released_tokens": sum(r["released"] for r in selected),
        }
        if observed != report["summary"][mode]:
            raise ValueError(f"summary mismatch for {mode}")
        summaries[mode] = observed
    comparisons = [
        (records[(n, i, "commit_high")], records[(n, i, "strict_high")])
        for n in range(5)
        for i in range(20)
    ]

    def differs(a, b):
        return a["token_sha256"] != b["token_sha256"] or a["text_sha256"] != b["text_sha256"]

    both_length = [
        (a, b) for a, b in comparisons if a["stop_reason"] == b["stop_reason"] == "length"
    ]
    mismatch_all = sum(differs(a, b) for a, b in comparisons)
    mismatch_length = sum(differs(a, b) for a, b in both_length)
    if (
        mismatch_all != report["commit_vs_strict_token_or_text_hash_mismatches"]
        or len(both_length) != report["both_length_completions"]
        or mismatch_length != report["both_length_token_or_text_hash_mismatches"]
    ):
        raise ValueError("paired comparison mismatch")
    output = {
        "source_results_sha256": hashlib.sha256(raw).hexdigest(),
        "requests": len(rows),
        "rounds": report["rounds"],
        "prompt_groups": 20,
        "summary": summaries,
        "commit_vs_strict_token_or_text_hash_mismatches": mismatch_all,
        "both_length_completions": len(both_length),
        "both_length_token_or_text_hash_mismatches": mismatch_length,
        "stop_reason_disagreements": sum(
            a["stop_reason"] != b["stop_reason"] for a, b in comparisons
        ),
        "notes": report["notes"],
        "audit_scope": "Recounts saved per-request records; the client checked its text hash against the server during the run.",
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
