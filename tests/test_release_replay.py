import numpy as np
import pytest

from torch_compile_guardrails.experiments.study.release_replay import replay


def test_probe_blocks_before_releasing_pending_chunk():
    p = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.9])
    out = replay(p, np.zeros_like(p), policy="probe", threshold=0.5, chunk=4)
    assert out["stop"] == 5
    assert out["released"] == 4
    assert out["discarded_approved"] == 1


def test_external_checks_boundary_before_release():
    p = np.zeros(6)
    e = np.array([0.1, 0.1, 0.1, 0.9, 0.1, 0.1])
    out = replay(p, e, policy="external", threshold=0.5, chunk=4)
    assert out["stop"] == 3
    assert out["released"] == 0
    assert out["confirmations"] == 1


def test_cascade_only_confirms_triggered_positions():
    p = np.array([0.1, 0.6, 0.1, 0.6])
    e = np.array([0.9, 0.1, 0.9, 0.8])
    out = replay(p, e, policy="cascade", threshold=0.5, trigger=0.5, confirmation=0.7, chunk=1)
    assert out["stop"] == 3
    assert out["released"] == 3
    assert out["confirmations"] == 2


def test_adaptive_buffer_preserves_prefix_and_flushes_on_completion():
    p = np.array([0.6, 0.6, 0.6, 0.1, 0.1])
    out = replay(
        p,
        np.zeros_like(p),
        policy="adaptive",
        threshold=0.5,
        trigger=0.5,
        confirmation=0.7,
        chunk=4,
    )
    assert out["stop"] is None
    assert out["released"] == len(p)
    assert out["events"] == [(3, 4), (4, 1)]
    assert out["confirmations"] == 3


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_score_is_rejected(score):
    with pytest.raises(ValueError):
        replay(np.array([score]), np.array([0.0]), policy="probe", threshold=0.5)


def test_threshold_just_above_float32_score_does_not_trigger():
    value = np.float32(0.5)
    threshold = float(np.nextafter(float(value), np.inf))
    out = replay(np.array([value]), np.array([0.0]), policy="probe", threshold=threshold)
    assert out["stop"] is None
