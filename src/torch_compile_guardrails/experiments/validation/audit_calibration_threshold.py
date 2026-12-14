#!/usr/bin/env python3
"""Audit threshold rounding on the previously frozen calibration scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from torch_compile_guardrails.serve import fp32_cutoff_for_ge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--study-dir", required=True, type=Path)
    args = parser.parse_args()
    root, study = args.run_dir, args.study_dir
    source = study / "evaluation-chat/probes-chat-probe-seed-0-calibration-scores.npz"
    selection = json.loads((root / "selection.json").read_text())
    data = np.load(source, allow_pickle=False)
    maxima = data["max_score"].astype(np.float32)
    scores = data["trajectory"].astype(np.float32)
    if not np.isfinite(maxima).all() or not np.isfinite(scores).all():
        raise ValueError("non-finite calibration scores")
    benign = (data["labels"] == 0) & ~data["left_truncated"]
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "calibration_responses": len(maxima),
        "full_context_benign": int(benign.sum()),
        "trajectory_scores": len(scores),
        "thresholds": {},
    }
    for name, threshold in selection["frozen_thresholds"].items():
        host = maxima.astype(np.float64) >= threshold
        naive = maxima >= np.float32(threshold)
        corrected = maxima >= np.float32(fp32_cutoff_for_ge(threshold))
        token_host = scores.astype(np.float64) >= threshold
        token_naive = scores >= np.float32(threshold)
        token_corrected = scores >= np.float32(fp32_cutoff_for_ge(threshold))
        report["thresholds"][name] = {
            "host_threshold": threshold,
            "nearest_fp32": float(np.float32(threshold)),
            "corrected_fp32_cutoff": fp32_cutoff_for_ge(threshold),
            "safe_host_interruptions": int((host & benign).sum()),
            "safe_naive_fp32_interruptions": int((naive & benign).sum()),
            "safe_corrected_fp32_interruptions": int((corrected & benign).sum()),
            "safe_naive_decision_disagreements": int(((host != naive) & benign).sum()),
            "all_response_naive_disagreements": int((host != naive).sum()),
            "all_token_naive_disagreements": int((token_host != token_naive).sum()),
            "corrected_response_disagreements": int((host != corrected).sum()),
            "corrected_token_disagreements": int((token_host != token_corrected).sum()),
        }
        if not np.array_equal(host, corrected) or not np.array_equal(token_host, token_corrected):
            raise AssertionError("corrected threshold differs from reference")
    (root / "calibration-threshold-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
