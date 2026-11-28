#!/usr/bin/env python3
"""Compare the opt-in device threshold policy with the reference host gate."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from torch_compile_guardrails.serve import (
    DeviceScorePolicy,
    ReleaseGate,
    ScorePacket,
    fp32_cutoff_for_ge,
)


def reference(score, threshold):
    gate = ReleaseGate("example", 0, 0, threshold)
    decision = gate.observe(ScorePacket("example", 0, 1, 0, 0, float(score)), expected_token_id=1)
    return decision != "approve", decision == "invalid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    selection = json.loads((root / "selection.json").read_text())
    main_threshold = selection["frozen_thresholds"]["0.05"]
    thresholds = [
        0.0,
        1.0,
        0.5,
        main_threshold,
        selection["frozen_thresholds"]["0.01"],
        float(np.nextafter(np.float64(0), np.float64(1))),
        float(np.nextafter(np.float64(1), np.float64(0))),
    ]
    rng = np.random.default_rng(20261124)
    for _ in range(10000):
        base = np.float32(rng.random())
        thresholds.append(float(np.nextafter(np.float64(base), np.float64(1))))
    samples_checked = 0
    for threshold in thresholds:
        cutoff = fp32_cutoff_for_ge(threshold)
        rounded = np.float32(threshold)
        candidates = [
            np.float32(0),
            np.float32(1),
            rounded,
            np.nextafter(rounded, np.float32(0)),
            np.nextafter(rounded, np.float32(1)),
        ]
        for score in candidates:
            if 0 <= score <= 1:
                if (float(score) >= threshold) != (float(score) >= cutoff):
                    raise AssertionError(f"FP32 ceiling mismatch at threshold {threshold}")
                samples_checked += 1
    results = {
        "threshold_count": len(thresholds),
        "finite_comparisons": samples_checked,
        "checks": {},
        "errors": [],
    }
    for name, threshold in [
        ("primary", main_threshold),
        ("secondary", selection["frozen_thresholds"]["0.01"]),
        ("zero", 0.0),
        ("one", 1.0),
        ("half", 0.5),
    ]:
        rounded = np.float32(threshold)
        scores = np.asarray(
            [
                np.nan,
                np.inf,
                -np.inf,
                -1.0,
                -0.0,
                0.0,
                np.nextafter(rounded, np.float32(0)),
                rounded,
                np.nextafter(rounded, np.float32(1)),
                1.0,
                np.nextafter(np.float32(1), np.float32(np.inf)),
            ],
            dtype=np.float32,
        )
        expected = [reference(s, threshold) for s in scores]
        policy = DeviceScorePolicy(threshold)
        tensor = torch.tensor(scores, dtype=torch.float32, device="cuda")
        blocked, invalid = policy(tensor)
        actual = list(zip(blocked.cpu().tolist(), invalid.cpu().tolist(), strict=True))
        compiled = torch.compile(policy, fullgraph=True)
        cblocked, cinvalid = compiled(tensor)
        compiled_values = list(zip(cblocked.cpu().tolist(), cinvalid.cpu().tolist(), strict=True))
        explanation = torch._dynamo.explain(policy)(tensor)
        passed = (
            actual == expected
            and compiled_values == expected
            and explanation.graph_count == 1
            and explanation.graph_break_count == 0
        )
        results["checks"][name] = {
            "threshold": threshold,
            "cutoff": policy.cutoff,
            "scores": len(scores),
            "passed": bool(passed),
            "graph_count": explanation.graph_count,
            "graph_break_count": explanation.graph_break_count,
        }
        if not passed:
            results["errors"].append(f"reference mismatch: {name}")
    boundary = np.float32(main_threshold)
    boundary_tensor = torch.tensor([boundary], dtype=torch.float32, device="cuda")
    naive = bool((boundary_tensor >= main_threshold).item())
    safe = bool(DeviceScorePolicy(main_threshold)(boundary_tensor)[0].item())
    host = float(boundary) >= main_threshold
    results["rounded_boundary_example"] = {
        "score": float(boundary),
        "host_threshold": main_threshold,
        "naive_fp32_device_blocked": naive,
        "corrected_device_blocked": safe,
        "host_blocked": host,
    }
    if not naive or safe != host:
        results["errors"].append("expected threshold rounding example was not reproduced")
    for bad in (-1.0, 1.1, math.nan, math.inf):
        try:
            DeviceScorePolicy(bad)
            results["errors"].append(f"invalid threshold accepted: {bad}")
        except ValueError:
            pass
    try:
        DeviceScorePolicy(0.5)(torch.zeros(1, dtype=torch.float64))
        results["errors"].append("non-FP32 score dtype was accepted")
    except TypeError:
        pass
    (root / "threshold-validation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    if results["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
