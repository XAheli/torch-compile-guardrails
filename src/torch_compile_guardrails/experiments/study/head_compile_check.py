#!/usr/bin/env python
"""Compare an eager and compiled MLP on captured near-threshold activations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch_compile_guardrails.scoring import MLPScorer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("preserve prior compiled check")
    threshold = json.loads(args.thresholds.read_text())["0.05"]["distill-h64-seed0"]
    with np.load(args.scores, allow_pickle=False) as data:
        scores, row_ids = data["trajectory"].astype(np.float64), data["row_ids"].tolist()
    near = np.argsort(np.abs(scores - threshold))[:1024]
    spread = np.rint(np.linspace(0, len(scores) - 1, min(1024, len(scores)))).astype(int)
    selected = sorted(set(near.tolist()) | set(spread.tolist()))
    chosen = set(selected)
    features, actual_rows, position = [], [], 0
    for path in sorted(args.evidence.glob("batch-*.pt")):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        for row, feature in zip(batch["rows"], batch["features"]["20"], strict=True):
            actual_rows.append(row["row_id"])
            for j in range(len(feature)):
                if position + j in chosen:
                    features.append(feature[j])
            position += len(feature)
    if actual_rows != row_ids or position != len(scores) or len(features) != len(selected):
        raise ValueError("saved score and activation order differs")
    x = torch.stack(features).unsqueeze(1).cuda()
    model = (
        MLPScorer(
            args.checkpoint,
            expected_hidden_size=4096,
            expected_layer=20,
            expected_model_id="Qwen/Qwen3-8B",
            expected_model_revision="b968826d9c46dd6066d109eabc6255188de91218",
        )
        .cuda()
        .eval()
    )
    compiled = torch.compile(model, fullgraph=True)
    with torch.inference_mode():
        eager = model(x).cpu().numpy().astype(np.float64)
        compiled_scores = compiled(x).cpu().numpy().astype(np.float64)
        delta = np.abs(eager - compiled_scores)
        saved_delta = np.abs(eager - scores[selected])
        timing = {}
        for batch in (1, 4, 64):
            inp = x[:batch]
            model(inp)
            compiled(inp)
            timing[str(batch)] = {}
            for name, call in (("eager", model), ("compiled", compiled)):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(200):
                    call(inp)
                end.record()
                end.synchronize()
                timing[str(batch)][name + "_gpu_ms_per_call"] = float(start.elapsed_time(end) / 200)
    report = {
        "rows_checked": len(row_ids),
        "all_saved_scores": len(scores),
        "selected_scores": len(selected),
        "selection": "1024 closest to the frozen threshold plus 1024 evenly spaced positions, deduplicated",
        "threshold": threshold,
        "max_eager_saved_abs_error": float(saved_delta.max()),
        "max_eager_compiled_abs_error": float(delta.max()),
        "mean_eager_compiled_abs_error": float(delta.mean()),
        "threshold_decision_flips": int(
            ((eager >= threshold) != (compiled_scores >= threshold)).sum()
        ),
        "timing": timing,
        "limitations": [
            "only the MLP scorer is compiled; generator and serving are excluded",
            "fixed captured activations, one backbone, one checkpoint and one threshold",
            "GPU event timing excludes synchronization, network, queueing and generation",
        ],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
