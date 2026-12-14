#!/usr/bin/env python
"""Measure scorer numerical drift and threshold flips on frozen real features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch_compile_guardrails.scoring import ScoringBackend, activation_score


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--responses", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4096)
    args = p.parse_args()
    trajectories, row_ids = [], []
    for path in sorted(args.features.glob("batch-*.pt")):
        shard = torch.load(path, map_location="cpu", weights_only=True)
        for row_id, traj, truncated in zip(
            shard["row_ids"], shard["trajectories"], shard["left_truncated"], strict=True
        ):
            if not truncated and len(traj):
                trajectories.append(traj)
                row_ids.append(row_id)
            if len(trajectories) >= args.responses:
                break
        if len(trajectories) >= args.responses:
            break
    if not trajectories:
        raise ValueError("no full-context trajectories")
    features = torch.cat(trajectories)
    probe = torch.load(args.probe, map_location="cpu", weights_only=True)
    weight, bias = probe["weight"].cuda(), probe["bias"].cuda()
    runners = {}
    for backend in ScoringBackend:

        def scorer(x, w, b, selected=backend):
            return activation_score(x, w, b, selected)

        runners[backend.value] = torch.compile(scorer, fullgraph=True)
    output = {name: [] for name in runners}
    output["native_eager"] = []
    with torch.inference_mode():
        for start in range(0, len(features), args.batch_size):
            batch = features[start : start + args.batch_size]
            count = len(batch)
            if count < args.batch_size:
                batch = torch.cat(
                    (
                        batch,
                        torch.zeros((args.batch_size - count, batch.shape[1]), dtype=batch.dtype),
                    )
                )
            x = batch.cuda().unsqueeze(1)
            output["native_eager"].append(
                activation_score(x, weight, bias, ScoringBackend.NATIVE)[:count].cpu()
            )
            for name, scorer in runners.items():
                output[name].append(scorer(x, weight, bias)[:count].cpu())
    results = {name: torch.cat(values).double().numpy() for name, values in output.items()}
    reference = results["native_eager"]
    summary = {}
    for name, values in results.items():
        errors = np.abs(values - reference)
        summary[name] = {
            "max_abs_error": float(errors.max()),
            "mean_abs_error": float(errors.mean()),
            "p99_abs_error": float(np.quantile(errors, 0.99)),
            "threshold_flips": {
                str(t): int(np.sum((values >= t) != (reference >= t)))
                for t in (0.5, args.threshold)
            },
        }
    payload = {
        "probe": str(args.probe),
        "response_count": len(row_ids),
        "score_count": len(reference),
        "row_ids": row_ids,
        "reference": "native eager FP32 contract",
        "batch_size": args.batch_size,
        "results": summary,
        "limitation": "head-only scores on stored teacher-forced features; excludes full-model and cached-execution differences",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "row_ids"}, indent=2))


if __name__ == "__main__":
    main()
