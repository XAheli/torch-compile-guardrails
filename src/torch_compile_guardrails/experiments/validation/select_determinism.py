#!/usr/bin/env python3
"""Freeze fixed continuations for post-hoc repeatability diagnosis."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeatability", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selection_path = args.repeatability / "private-selection.json"
    records_path = args.repeatability / "output/private-records.json"
    summary_path = args.repeatability / "output/summary.json"
    audit_path = args.audit / "summary.json"
    audit = json.loads(audit_path.read_text())
    if audit["errors"] or audit["input_sha256"]["private_records"] != sha(records_path):
        raise ValueError("repeatability audit failed or records changed")
    selection = json.loads(selection_path.read_text())
    summary = json.loads(summary_path.read_text())
    rows = json.loads(records_path.read_text())["records"]
    if summary["selection_sha256"] != sha(selection_path):
        raise ValueError("repeatability selection changed")
    recorded = {}
    for row in rows:
        if row["mode"] == "approval":
            key = (row["prompt_index"], row["repeat"])
            if key in recorded:
                raise ValueError("duplicate ordinary approval repeat")
            recorded[key] = row
    candidates = []
    for case in selection["cases"]:
        if case["stratum"] != "prior_mismatch":
            continue
        index = case["prompt_index"]
        group = [recorded[(index, n)] for n in range(5)]
        if len({row["token_sha256"] for row in group}) < 2:
            continue
        if any(row["stop_reason"] != "length" or len(row["ids"]) != 32 for row in group):
            raise ValueError("candidate is not a 32-token length completion")
        canonical = group[0]["ids"]
        positions = [
            position
            for row in group[1:]
            if (position := first_difference(canonical, row["ids"])) is not None
        ]
        candidates.append(
            {
                "prompt_index": index,
                "fixed_token_ids": canonical,
                "prior_first_divergence": min(positions),
            }
        )
    candidates.sort(
        key=lambda row: hashlib.sha256(f"fixed-20261125:{row['prompt_index']}".encode()).hexdigest()
    )
    cases = candidates[:3]
    if not cases:
        raise ValueError("no variable ordinary-approval cases")
    output = {
        "repeatability_selection_sha256": sha(selection_path),
        "repeatability_summary_sha256": sha(summary_path),
        "repeatability_records_sha256": sha(records_path),
        "repeatability_audit_sha256": sha(audit_path),
        "latency_selection_sha256": selection["latency_selection_sha256"],
        "cases": cases,
        "rule": "up to three prior-mismatch prompts with within-approval token variation, ranked by fixed hash; repeat zero supplies the fixed continuation",
        "limitations": ["Post-hoc selected fixture, not a population sample or safety evaluation."],
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected": len(cases), "variable_candidates": len(candidates)}))


if __name__ == "__main__":
    main()
