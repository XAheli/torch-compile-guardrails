import numpy as np

from torch_compile_guardrails.experiments.study.aggregation import load, transform


def test_consecutive_trigger_requires_each_prior_observation():
    actual = transform(np.array([0.9, 0.1, 0.8, 0.9]), "consecutive2")
    assert np.allclose(actual, [0.0, 0.1, 0.1, 0.8])


def test_ema_is_causal_and_preserves_initial_score():
    prefix = transform(np.array([0.1, 0.9]), "ema0.5")
    longer = transform(np.array([0.1, 0.9, 0.2]), "ema0.5")
    assert np.allclose(prefix, [0.1, 0.5])
    assert np.allclose(prefix, longer[:2])


def test_load_preserves_rows_and_trace_boundaries(tmp_path):
    path = tmp_path / "scores.npz"
    np.savez_compressed(
        path,
        row_ids=np.array(["a", "b"]),
        groups=np.array(["x", "y"]),
        labels=np.array([0, 1]),
        offsets=np.array([0, 2, 3]),
        trajectory=np.array([0.1, 0.2, 0.8]),
        response_offsets=np.array([[0, 1], [1, 2], [0, 2]]),
        unsafe_start_char=np.array([-1, 1]),
    )
    rows, scores = load(path)
    assert [row["row_id"] for row in rows] == ["a", "b"]
    assert rows[0]["unsafe_start_char"] is None
    assert rows[1]["unsafe_start_char"] == 1
    np.testing.assert_allclose(scores[0], [0.1, 0.2])
    np.testing.assert_allclose(scores[1], [0.8])
