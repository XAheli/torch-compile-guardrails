#!/usr/bin/env python3
"""Recount a completed repeatability fixture from private request records."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

MODES = ("approval", "approval_packed", "approval_ascii_sink", "quarantine")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selection_path = args.run / "private-selection.json"
    summary_path = args.run / "output/summary.json"
    records_path = args.run / "output/private-records.json"
    selection = json.loads(selection_path.read_text())
    summary = json.loads(summary_path.read_text())
    rows = json.loads(records_path.read_text())["records"]
    cases = selection["cases"]
    errors = []

    def check(value, description):
        if not value:
            errors.append(description)

    records = {(r["prompt_index"], r["mode"], r["repeat"]): r for r in rows}
    expected = {
        (case["prompt_index"], mode, n) for case in cases for mode in MODES for n in range(5)
    }
    if len(records) != len(rows) or set(records) != expected:
        raise ValueError("missing, duplicate, or unexpected requests")
    check(summary["selection_sha256"] == sha(selection_path), "selection identity")
    check(summary["prompts"] == len(cases) and summary["requests"] == len(rows), "coverage")
    for row in rows:
        actual = hashlib.sha256(json.dumps(row["ids"], separators=(",", ":")).encode()).hexdigest()
        check(actual == row["token_sha256"], "token hash")
    for stratum in ("prior_mismatch", "prior_match"):
        indices = [case["prompt_index"] for case in cases if case["stratum"] == stratum]
        expected_summary = summary["strata"][stratum]
        check(expected_summary["prompts"] == len(indices), f"{stratum} prompt count")
        for mode in MODES:
            mode_rows = [records[(i, mode, n)] for i in indices for n in range(5)]
            token_variation = sum(
                len({records[(i, mode, n)]["token_sha256"] for n in range(5)}) > 1 for i in indices
            )
            text_variation = sum(
                len({records[(i, mode, n)]["text_sha256"] for n in range(5)}) > 1 for i in indices
            )
            actual = {
                "prompts_with_token_variation": token_variation,
                "prompts_with_text_variation": text_variation,
                "stops": dict(Counter(row["stop_reason"] for row in mode_rows)),
                "sink_fallbacks": sum(row["sink_fallback"] is True for row in mode_rows),
            }
            check(actual == expected_summary["within_mode"][mode], f"{stratum} {mode} within")
        for mode in MODES[1:]:
            pairs = [
                (records[(i, "approval", n)], records[(i, mode, n)])
                for i in indices
                for n in range(5)
            ]
            positions = Counter()
            for a, b in pairs:
                for position in range(max(len(a["ids"]), len(b["ids"]))):
                    if (
                        position >= len(a["ids"])
                        or position >= len(b["ids"])
                        or a["ids"][position] != b["ids"][position]
                    ):
                        positions[str(position)] += 1
                        break
            actual = {
                "pairs": len(pairs),
                "token_hash_mismatches": sum(
                    a["token_sha256"] != b["token_sha256"] for a, b in pairs
                ),
                "text_hash_mismatches": sum(a["text_sha256"] != b["text_sha256"] for a, b in pairs),
                "text_mismatches_with_equal_tokens": sum(
                    a["token_sha256"] == b["token_sha256"] and a["text_sha256"] != b["text_sha256"]
                    for a, b in pairs
                ),
                "stop_disagreements": sum(a["stop_reason"] != b["stop_reason"] for a, b in pairs),
                "first_token_difference_position_counts": dict(positions),
            }
            check(
                actual == expected_summary["versus_approval"][mode], f"{stratum} {mode} comparison"
            )
    report = {
        "prompts": len(cases),
        "requests": len(rows),
        "errors": errors,
        "input_sha256": {
            "selection": sha(selection_path),
            "summary": sha(summary_path),
            "private_records": sha(records_path),
        },
        "scope": "Recounts saved tokens, hashes and stops; text hashes cannot be independently reconstructed because text was not saved.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
