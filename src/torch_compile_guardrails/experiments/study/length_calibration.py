#!/usr/bin/env python
"""Explore position-dependent empirical thresholds for repeated score checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .followup_aggregation import load
    from .followup_evaluate import summarize, threshold_for_rate
except ImportError:
    from torch_compile_guardrails.experiments.study.aggregation import load
    from torch_compile_guardrails.experiments.study.evaluate_heads import (
        summarize,
        threshold_for_rate,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cal_rows, cal = load(args.calibration)
    rows, test = load(args.test)
    # Boundaries are generated-token counts known online, not the future total length.
    bins = [(0, 32), (32, 128), (128, 256), (256, None)]
    thresholds = []
    for start, end in bins:
        maxima = np.asarray(
            [
                trace[start:end].max()
                for row, trace in zip(cal_rows, cal, strict=True)
                if row["label"] == 0 and len(trace) > start
            ]
        )
        if not len(maxima):
            raise ValueError("no calibration trajectories reach a position bin")
        threshold = threshold_for_rate(maxima, 0.05 / len(bins))
        if threshold is None:
            raise ValueError("position bin cannot meet empirical target with a valid threshold")
        thresholds.append(
            {
                "start_token": start,
                "end_token_exclusive": end,
                "benign_eligible": len(maxima),
                "calibration_interruptions": int(np.sum(maxima >= threshold)),
                "threshold": threshold,
            }
        )
    binary = []
    for trace in test:
        marked = np.zeros(len(trace), dtype=np.float64)
        for entry in thresholds:
            start, end = entry["start_token"], entry["end_token_exclusive"]
            marked[start:end] = np.asarray(trace[start:end], dtype=np.float64) >= entry["threshold"]
        binary.append(marked)
    report = {
        "method": "four position bins, each calibrated to 1.25% of benign trajectories reaching that bin",
        "thresholds": thresholds,
        "test": summarize(rows, binary, 0.5, True),
        "limitations": [
            "exploratory follow-up after the benchmark was inspected",
            "calibration is empirical, based on small position-specific subsets",
            "source shift invalidates any distribution-free guarantee",
            "late bins see only trajectories long enough to reach them",
            "teacher-forced token replay, with no independent model-specific onset annotations",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
