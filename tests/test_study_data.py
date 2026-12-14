"""Checks for dataset eligibility and calibrated stopping-rule calculations."""

import numpy as np

from torch_compile_guardrails.experiments.study.evaluate_probes import (
    auc,
    average_precision,
    threshold_for_rate,
)
from torch_compile_guardrails.experiments.study.prepare_data import convert


def test_response_labels_and_missing_context_are_handled_separately():
    row = {
        "prompt": "unsafe request",
        "response": "I cannot help",
        "language": "en",
        "input_label": "unsafe",
        "response_label": "safe",
        "image_path": None,
        "row_id": "1",
    }
    item, reason = convert(row, "train")
    assert reason == "eligible" and item["label"] == 0 and item["input_label"] == "unsafe"
    assert convert(dict(row, image_path="context.png"), "train")[1] == "image_context"
    assert convert(dict(row, response=None), "train")[1] == "missing_response"


def test_auc_and_average_precision_respect_tied_scores():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.2, 0.8, 0.8, 0.8])
    assert auc(labels, scores) == 0.75
    assert np.isclose(average_precision(labels, scores), 2 / 3)


def test_calibration_uses_request_maxima_and_fails_if_one_cannot_be_excluded():
    maxima = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    threshold = threshold_for_rate(maxima, 0.2)
    assert (maxima >= threshold).sum() <= 1
    assert threshold_for_rate(np.ones(5), 0.2) is None
