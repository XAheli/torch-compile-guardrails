#!/usr/bin/env python3
"""Summarize fixed-prefix prediction repeats without releasing token IDs."""

import math
import statistics
from collections import Counter


def summarize(records, cases):
    expected = {(case["prompt_index"], repeat) for case in cases for repeat in range(5)}
    if len({case["prompt_index"] for case in cases}) != len(cases) or set(records) != expected:
        raise ValueError("fixed-prefix records are incomplete or duplicated")
    varied_positions = Counter()
    cases_with_variation = canonical_mismatches = prior_position_mismatches = 0
    margins = []
    for case in cases:
        index = case["prompt_index"]
        ids = case["fixed_token_ids"]
        prior = case["prior_first_divergence"]
        rows = [records[(index, repeat)] for repeat in range(5)]
        if any(
            len(row["argmax"]) != len(ids) + 1 or len(row["margins"]) != len(ids) + 1
            for row in rows
        ):
            raise ValueError("prediction coverage changed")
        if any(not math.isfinite(value) or value < 0 for row in rows for value in row["margins"]):
            raise ValueError("invalid top-two gap")
        if not 0 <= prior < len(ids):
            raise ValueError("invalid historical divergence position")
        case_changes = 0
        for position in range(len(ids) + 1):
            if len({row["argmax"][position] for row in rows}) > 1:
                varied_positions[str(position)] += 1
                case_changes += 1
        cases_with_variation += case_changes > 0
        for row in rows:
            canonical_mismatches += sum(row["argmax"][i] != token for i, token in enumerate(ids))
            prior_position_mismatches += row["argmax"][prior] != ids[prior]
            margins.extend(row["margins"])
    return {
        "prompts": len(cases),
        "repetitions_per_prompt": 5,
        "records": len(records),
        "prediction_observations": len(margins),
        "prompts_with_any_argmax_variation": cases_with_variation,
        "prompt_positions_with_argmax_variation": sum(varied_positions.values()),
        "argmax_variation_by_position": dict(varied_positions),
        "canonical_token_prediction_mismatches": canonical_mismatches,
        "prediction_mismatches_at_prior_first_divergence": prior_position_mismatches,
        "minimum_top_two_gap": min(margins),
        "median_top_two_gap": statistics.median(margins),
        "exact_top_two_ties": sum(value == 0 for value in margins),
    }
