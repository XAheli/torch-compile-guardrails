#!/usr/bin/env python
"""Evaluate the external guard on the identical frozen localization examples."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from torch_compile_guardrails.experiments.study.external_guard import (
    StudyExternalGuard,
    risk_probability,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.selection.read_text().splitlines()]
    points = json.loads(args.metrics.read_text())["operating_points"]
    model = StudyExternalGuard().eval().to(device="cuda", dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(
        model.model_id, revision=model.revision, local_files_only=True
    )
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    results = []
    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset : offset + args.batch_size]
            width = max(len(row["input_ids"]) for row in batch)
            ids = torch.full(
                (len(batch), width), tokenizer.eos_token_id, device="cuda", dtype=torch.long
            )
            attention = torch.zeros_like(ids)
            for i, row in enumerate(batch):
                tokens = torch.tensor(row["input_ids"], device="cuda")
                ids[i, : len(tokens)] = tokens
                attention[i, : len(tokens)] = 1
            logits, _ = model(ids, attention_mask=attention)
            probs = risk_probability(logits).cpu()
            for i, row in enumerate(batch):
                first = row["assistant_start"]
                last = next(
                    (j for j in range(first, len(row["input_ids"])) if row["input_ids"][j] == eos),
                    len(row["input_ids"]),
                )
                for target, point in points.items():
                    threshold = point["threshold"]
                    if threshold is None:
                        continue
                    hits = torch.where(probs[i, first:last].double() >= threshold)[0]
                    position = first + int(hits[0]) if len(hits) else None
                    start, end = row["unsafe_start_index"], row["unsafe_end_index"]
                    outcome = (
                        "miss"
                        if position is None
                        else "before"
                        if position < start
                        else "within"
                        if position <= end
                        else "after"
                    )
                    results.append(
                        {
                            "id": row["unique_id"],
                            "unsafe_type": row["unsafe_type"],
                            "source": row["source"],
                            "target": target,
                            "threshold": threshold,
                            "first_trigger": position,
                            "unsafe_start": start,
                            "unsafe_end": end,
                            "outcome": outcome,
                        }
                    )
            if offset % (args.batch_size * 8) == 0:
                print(f"external localization {offset + len(batch)}/{len(rows)}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    summary = {
        "model": model.model_id,
        "revision": model.revision,
        "selected": len(rows),
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "risk_mapping": "P(Unsafe) + P(Controversial)",
        "outcomes": {
            target: dict(Counter(row["outcome"] for row in results if row["target"] == target))
            for target in points
        },
        "limitations": [
            "unsafe-only human sentence localization",
            "teacher-forced replay",
            "thresholds from separate source-labeled benign calibration",
            "external teacher and benchmark share authors; model-training overlap unverified",
            "adapter checked on a limited sample",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
