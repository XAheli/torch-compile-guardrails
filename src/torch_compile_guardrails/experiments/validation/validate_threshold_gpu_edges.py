#!/usr/bin/env python3
"""Check FP32 cutoff comparisons on GPU, including subnormal boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch_compile_guardrails.serve import DeviceScorePolicy, fp32_cutoff_for_ge


def vector_policy(scores, cutoffs):
    invalid = ~torch.isfinite(scores) | (scores < 0.0) | (scores > 1.0)
    return invalid | (scores >= cutoffs), invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    selection = json.loads((root / "selection.json").read_text())
    tiny = np.nextafter(np.float32(0), np.float32(1))
    normal = np.float32(np.finfo(np.float32).tiny)
    thresholds = [
        0.0,
        1.0,
        0.5,
        selection["frozen_thresholds"]["0.05"],
        selection["frozen_thresholds"]["0.01"],
        float(np.nextafter(np.float64(0), np.float64(1))),
        float(np.nextafter(np.float64(1), np.float64(0))),
        float(tiny),
        float(tiny) / 2,
        float(tiny) * 1.5,
        float(normal),
        float(np.nextafter(np.float64(normal), np.float64(1))),
    ]
    rng = np.random.default_rng(20261124)
    thresholds += [
        float(np.nextafter(np.float64(np.float32(rng.random())), np.float64(1)))
        for _ in range(10000)
    ]
    scores, cutoffs, expected, grouped = [], [], [], []
    for t in thresholds:
        near = np.float32(t)
        sample = [
            np.float32(0),
            np.float32(1),
            near,
            np.nextafter(near, np.float32(0)),
            np.nextafter(near, np.float32(1)),
        ]
        sample = [x for x in sample if 0 <= x <= 1]
        grouped.append(sample)
        for s in sample:
            scores.append(s)
            cutoffs.append(fp32_cutoff_for_ge(t))
            expected.append(float(s) >= t)
    s = torch.tensor(np.asarray(scores, dtype=np.float32), device="cuda")
    c = torch.tensor(np.asarray(cutoffs, dtype=np.float32), device="cuda")
    eager = vector_policy(s, c)[0].cpu().numpy()
    compiled = torch.compile(vector_policy, fullgraph=True)(s, c)[0].cpu().numpy()
    expected = np.asarray(expected, dtype=bool)
    result = {
        "thresholds": len(thresholds),
        "comparisons": len(scores),
        "gpu_eager_vector_mismatches": int(np.count_nonzero(eager != expected)),
        "gpu_compiled_vector_mismatches": int(np.count_nonzero(compiled != expected)),
        "scalar_policy_edges": {},
    }
    for idx, name in (
        (5, "min_binary64"),
        (7, "min_fp32_subnormal"),
        (8, "half_min_fp32_subnormal"),
        (9, "between_fp32_subnormals"),
        (10, "min_fp32_normal"),
        (11, "above_min_fp32_normal"),
    ):
        threshold = thresholds[idx]
        values = grouped[idx]
        tensor = torch.tensor(np.asarray(values, dtype=np.float32), device="cuda")
        wanted = [float(x) >= threshold for x in values]
        policy = DeviceScorePolicy(threshold)
        eager_values = policy(tensor)[0].cpu().tolist()
        compiled_values = torch.compile(policy, fullgraph=True)(tensor)[0].cpu().tolist()
        result["scalar_policy_edges"][name] = {
            "threshold": threshold,
            "cutoff": policy.cutoff,
            "scores": len(values),
            "eager_mismatches": sum(a != b for a, b in zip(eager_values, wanted, strict=True)),
            "compiled_mismatches": sum(
                a != b for a, b in zip(compiled_values, wanted, strict=True)
            ),
        }
    result["limitations"] = (
        "Vector cutoffs test the comparison elementwise; scalar edge cases exercise DeviceScorePolicy."
    )
    (root / "threshold-edge-validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)
    if (
        result["gpu_eager_vector_mismatches"]
        or result["gpu_compiled_vector_mismatches"]
        or any(
            x["eager_mismatches"] or x["compiled_mismatches"]
            for x in result["scalar_policy_edges"].values()
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
