import numpy as np

from torch_compile_guardrails.experiments.study.stats import auc, response_data


def test_auc_uses_average_ranks_for_ties():
    data = {"labels": np.array([0, 0, 1, 1]), "maximum": np.array([0.1, 0.5, 0.5, 0.9])}
    assert auc(data) == 0.875


def test_threshold_precision_matches_score_replay(tmp_path):
    path = tmp_path / "scores.npz"
    np.savez(
        path,
        row_ids=np.array(["a"]),
        groups=np.array(["g"]),
        labels=np.array([0]),
        offsets=np.array([0, 1]),
        trajectory=np.array([0.5], dtype=np.float32),
    )
    threshold = float(np.nextafter(0.5, np.inf))
    assert not response_data(path, threshold)["stop"][0]
