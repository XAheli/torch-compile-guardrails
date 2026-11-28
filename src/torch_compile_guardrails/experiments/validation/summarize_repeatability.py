#!/usr/bin/env python3
"""Aggregate repeated output records without exposing token IDs or text."""

import hashlib
import json
from collections import Counter

MODES = ("approval", "approval_packed", "approval_ascii_sink", "quarantine")


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def summarize_records(records, cases):
    expected = {
        (case["prompt_index"], mode, repeat)
        for case in cases
        for mode in MODES
        for repeat in range(5)
    }
    if len({case["prompt_index"] for case in cases}) != len(cases) or set(records) != expected:
        raise ValueError("repeatability requests incomplete or duplicated")
    for row in records.values():
        token_sha = hashlib.sha256(
            json.dumps(row["ids"], separators=(",", ":")).encode()
        ).hexdigest()
        if token_sha != row["token_sha256"]:
            raise ValueError("saved token hash does not match token IDs")
    strata = {}
    for stratum in ("prior_mismatch", "prior_match"):
        indices = [case["prompt_index"] for case in cases if case["stratum"] == stratum]
        within, across = {}, {}
        for mode in MODES:
            groups = [[records[(index, mode, repeat)] for repeat in range(5)] for index in indices]
            within[mode] = {
                "prompts_with_token_variation": sum(
                    len({row["token_sha256"] for row in group}) > 1 for group in groups
                ),
                "prompts_with_text_variation": sum(
                    len({row["text_sha256"] for row in group}) > 1 for group in groups
                ),
                "stops": dict(Counter(row["stop_reason"] for group in groups for row in group)),
                "sink_fallbacks": sum(
                    row["sink_fallback"] is True for group in groups for row in group
                ),
            }
        for mode in MODES[1:]:
            pairs = [
                (records[(index, "approval", repeat)], records[(index, mode, repeat)])
                for index in indices
                for repeat in range(5)
            ]
            positions = Counter(
                str(position)
                for a, b in pairs
                if (position := first_difference(a["ids"], b["ids"])) is not None
            )
            across[mode] = {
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
        strata[stratum] = {
            "prompts": len(indices),
            "within_mode": within,
            "versus_approval": across,
        }
    return strata
