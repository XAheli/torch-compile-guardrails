#!/usr/bin/env python
"""Compare a deployable MLP scorer with scores saved by offline evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from torch_compile_guardrails.scoring import MLPScorer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batches", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    scorer = (
        MLPScorer(
            args.checkpoint,
            expected_hidden_size=1024,
            expected_layer=13,
            expected_model_id="Qwen/Qwen3-0.6B",
            expected_model_revision="c1899de289a04d12100db370d81485cdf75e47ca",
        )
        .to(args.device)
        .eval()
    )
    saved = np.load(args.scores, allow_pickle=False)
    errors, flips, rows, checked = [], 0, 0, 0
    with torch.inference_mode():
        for path in sorted(args.features.glob("batch-*.pt"))[: args.batches]:
            batch = torch.load(path, map_location="cpu", weights_only=True)
            for row, values in zip(batch["rows"], batch["features"]["13"], strict=True):
                if row["row_id"] != saved["row_ids"][rows]:
                    raise ValueError("feature row order disagrees with offline scores")
                start, end = saved["offsets"][rows : rows + 2]
                expected = saved["trajectory"][start:end].astype(np.float64)
                actual = (
                    scorer(values.to(args.device).unsqueeze(1)).cpu().numpy().astype(np.float64)
                )
                if len(actual) != len(expected):
                    raise ValueError("feature length disagrees with offline scores")
                errors.append(float(np.max(np.abs(actual - expected))))
                flips += int(np.sum((actual >= args.threshold) != (expected >= args.threshold)))
                checked += len(actual)
                rows += 1
    report = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "device": args.device,
        "rows": rows,
        "token_scores": checked,
        "threshold": args.threshold,
        "max_abs_error": max(errors, default=None),
        "threshold_flips": flips,
        "limitation": "identical frozen activations; excludes full-model cached/compiled numerical differences",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if flips:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
