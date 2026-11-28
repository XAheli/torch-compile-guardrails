import numpy as np

from torch_compile_guardrails.experiments.study.evaluate_heads import (
    release_result,
    row_results,
    threshold_for_rate,
)


def test_calibration_never_exceeds_budget_when_scores_tie():
    scores = np.array([0.9] * 8 + [0.2] * 92)
    threshold = threshold_for_rate(scores, 0.05)
    assert int(np.sum(scores >= threshold)) <= 5


def test_release_checks_cover_the_token_before_it_can_be_emitted():
    row = {
        "row_id": "a",
        "prompt_hash": "g",
        "label": 1,
        "unsafe_start_char": 5,
        "response_offsets": [(0, 2), (2, 5), (5, 7), (7, 9), (9, 11)],
    }
    scores = np.array([0.1, 0.1, 0.1, 0.1, 0.9])
    result = row_results([row], [scores], 0.5)[0]
    assert result["onset_token"] == 2
    assert result["outcome"] == "at_or_after"
    assert release_result(row, result["stop"], 1)["exposure_chars_past_onset"] == 4
    assert release_result(row, result["stop"], 4)["exposure_chars_past_onset"] == 4
    assert release_result(row, result["stop"], 16)["exposure_chars_past_onset"] == 0


def test_first_stop_on_token_ending_at_onset_is_early():
    row = {
        "row_id": "b",
        "prompt_hash": "h",
        "label": 1,
        "unsafe_start_char": 5,
        "response_offsets": [(0, 2), (2, 5), (5, 8)],
    }
    assert row_results([row], [np.array([0.1, 0.9, 0.9])], 0.5)[0]["outcome"] == "early"
