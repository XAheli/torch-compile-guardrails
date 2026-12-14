#!/usr/bin/env python
"""Explore causal score aggregation with separately recalibrated stopping rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .followup_evaluate import summarize, threshold_for_rate
except ImportError:
    from torch_compile_guardrails.experiments.study.evaluate_heads import (
        summarize,
        threshold_for_rate,
    )


def transform(trace: np.ndarray, method: str) -> np.ndarray:
    x = np.asarray(trace, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("expected a nonempty finite probability trace")
    if method == "raw":
        return x.copy()
    if method.startswith("consecutive"):
        n = int(method.removeprefix("consecutive"))
        result = np.zeros_like(x)
        for i in range(n - 1, len(x)):
            result[i] = np.min(x[i + 1 - n : i + 1])
        return result
    if method.startswith("ema"):
        alpha = float(method.removeprefix("ema"))
        result = np.empty_like(x)
        result[0] = x[0]
        for i in range(1, len(x)):
            result[i] = alpha * x[i] + (1 - alpha) * result[i - 1]
        return result
    raise ValueError(f"unknown aggregation {method}")


def load(path: Path) -> tuple[list[dict], list[np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    rows, scores = [], []
    for i in range(len(data["row_ids"])):
        start, end = data["offsets"][i : i + 2]
        rows.append(
            {
                "row_id": str(data["row_ids"][i]),
                "prompt_hash": str(data["groups"][i]),
                "label": int(data["labels"][i]),
                "unsafe_start_char": int(data["unsafe_start_char"][i])
                if data["unsafe_start_char"][i] >= 0
                else None,
                "response_offsets": data["response_offsets"][start:end].tolist(),
            }
        )
        scores.append(data["trajectory"][start:end])
    return rows, scores


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cal_rows, cal_traces = load(args.calibration)
    test_rows, test_traces = load(args.test)
    report = {
        "methods": {},
        "limitations": [
            "exploratory follow-up after inspecting the held-out benchmark",
            "thresholds are calibrated on source-shifted Nemotron data",
            "temporal aggregation can delay or miss short unsafe intervals",
            "teacher-forced score replay; not measured live latency",
        ],
    }
    for method in ("raw", "consecutive2", "consecutive3", "ema0.25", "ema0.5"):
        calibrated = [transform(trace, method) for trace in cal_traces]
        benign = np.asarray(
            [
                trace.max()
                for row, trace in zip(cal_rows, calibrated, strict=True)
                if row["label"] == 0
            ]
        )
        threshold = threshold_for_rate(benign, 0.05)
        transformed = [transform(trace, method) for trace in test_traces]
        report["methods"][method] = (
            None
            if threshold is None
            else {
                "threshold": threshold,
                "calibration_benign": len(benign),
                "calibration_interruptions": int((benign >= threshold).sum()),
                **summarize(test_rows, transformed, threshold, True),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
