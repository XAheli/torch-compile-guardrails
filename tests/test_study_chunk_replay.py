import numpy as np
import pytest

from torch_compile_guardrails.experiments.study.chunk_replay import replay


def test_chunk_replay_discards_unreleased_approved_tokens_on_block():
    scores = np.array([0.1] * 6 + [0.9, 0.1])
    result = replay(scores, threshold=0.5, chunk=4)
    assert result["first_stop_index"] == 6
    assert result["released"] == 4
    assert result["approved_discarded"] == 2
    assert result["first_release_after_checks"] == 4


def test_chunk_replay_flushes_final_short_chunk_only_on_success():
    result = replay(np.array([0.1] * 6), threshold=0.5, chunk=4)
    assert result["released"] == 6
    assert result["approved_discarded"] == 0
    assert replay(np.array([0.1, np.nan]), 0.5, 4)["released"] == 0


def test_chunk_replay_preserves_threshold_between_float32_values():
    value = np.float32(0.75)
    threshold = np.nextafter(float(value), np.inf)
    assert replay(np.array([value]), threshold, 1)["stop_reason"] is None
    assert replay(np.array([value]), float(value), 1)["stop_reason"] == "block"


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1])
def test_chunk_replay_fails_closed_on_invalid_probability(bad):
    assert replay(np.array([0.1, bad]), 0.5, 1)["stop_reason"] == "invalid"
