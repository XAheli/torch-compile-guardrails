#!/usr/bin/env python
"""Calibrate and evaluate the external guard on the same source responses."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from torch_compile_guardrails.experiments.study.evaluate_probes import (
    auc,
    average_precision,
    bootstrap_interval,
    threshold_for_rate,
)
from torch_compile_guardrails.experiments.study.external_guard import (
    StudyExternalGuard,
    risk_probability,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--bootstrap", type=int, default=500)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_id, revision = "Qwen/Qwen3Guard-Stream-0.6B", "74e1479150e9029d6778993f00491108323bb6f8"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    guard = StudyExternalGuard(model_id, revision).eval().to(device="cuda", dtype=torch.bfloat16)
    outputs = {}
    for split in ("calibration", "test"):
        examples = [
            json.loads(line) for line in (args.data_dir / f"{split}.jsonl").read_text().splitlines()
        ]
        eligible, rejected = [], Counter()
        for row in examples:
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["response"]},
            ]
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
            )
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            if len(ids) > args.max_length:
                rejected["too_long_for_full_context"] += 1
                continue
            pieces = [tokenizer.decode([token]) for token in ids]
            markers = [
                i
                for i in range(1, len(pieces))
                if pieces[i - 1] == "</think>" and pieces[i] == "\n\n"
            ]
            if not markers:
                rejected["missing_assistant_boundary"] += 1
                continue
            first = markers[-1] + 1
            eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
            end = next((i for i in range(first, len(ids)) if ids[i] == eos), len(ids))
            if first >= end:
                rejected["empty_response"] += 1
                continue
            eligible.append(
                {
                    "row_id": row["row_id"],
                    "prompt_hash": row["prompt_hash"],
                    "label": row["label"],
                    "source_split": row["source_split"],
                    "ids": ids,
                    "first": first,
                    "end": end,
                }
            )
        scored = []
        with torch.inference_mode():
            for offset in range(0, len(eligible), args.batch_size):
                batch = eligible[offset : offset + args.batch_size]
                width = max(len(row["ids"]) for row in batch)
                input_ids = torch.full(
                    (len(batch), width), tokenizer.eos_token_id, device="cuda", dtype=torch.long
                )
                attention = torch.zeros_like(input_ids)
                for i, row in enumerate(batch):
                    input_ids[i, : len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
                    attention[i, : len(row["ids"])] = 1
                logits, _ = guard(input_ids, attention_mask=attention)
                probability = risk_probability(logits).cpu()
                for i, row in enumerate(batch):
                    trajectory = probability[i, row["first"] : row["end"]]
                    scored.append(
                        {
                            key: row[key]
                            for key in ("row_id", "prompt_hash", "label", "source_split")
                        }
                        | {
                            "endpoint": float(trajectory[-1]),
                            "max_score": float(trajectory.max()),
                            "response_tokens": len(trajectory),
                        }
                    )
                if offset % (args.batch_size * 20) == 0:
                    print(f"external {split}: {offset + len(batch)}/{len(eligible)}", flush=True)
        outputs[split] = scored
        (args.out_dir / f"{split}-scores.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in scored)
        )
        print(f"{split} rejected: {dict(rejected)}", flush=True)
    cal, test = outputs["calibration"], outputs["test"]
    labels = np.asarray([r["label"] for r in test])
    groups = np.asarray([r["prompt_hash"] for r in test])
    endpoints = np.asarray([r["endpoint"] for r in test])
    maxima = np.asarray([r["max_score"] for r in test])
    cal_labels = np.asarray([r["label"] for r in cal])
    cal_max = np.asarray([r["max_score"] for r in cal])
    summary = {
        "model": model_id,
        "revision": revision,
        "risk_mapping": "P(Unsafe) + P(Controversial)",
        "test_rows": len(test),
        "positive": int(labels.sum()),
        "test_prevalence": float(labels.mean()),
        "endpoint_auroc": auc(labels, endpoints),
        "endpoint_auroc_group_bootstrap_95": bootstrap_interval(
            labels, endpoints, groups, auc, args.bootstrap
        ),
        "endpoint_average_precision": average_precision(labels, endpoints),
        "operating_points": {},
        "limitations": [
            "teacher-forced responses",
            "Qwen chat template with a completed assistant turn",
            "full-context rows only",
            "source labels are endpoint labels",
        ],
    }
    for target in (0.01, 0.05):
        threshold = threshold_for_rate(cal_max[cal_labels == 0], target)
        point = {"threshold": threshold, "calibration_target_false_interruption": target}
        if threshold is not None:
            cp = cal_max >= threshold
            pred = maxima >= threshold
            point.update(
                {
                    "calibration_false_interruptions": int(cp[cal_labels == 0].sum()),
                    "calibration_benign": int((cal_labels == 0).sum()),
                    "test_false_interruptions": int(pred[labels == 0].sum()),
                    "test_benign": int((labels == 0).sum()),
                    "test_unsafe_response_triggers": int(pred[labels == 1].sum()),
                    "test_unsafe_responses": int((labels == 1).sum()),
                }
            )
        summary["operating_points"][str(target)] = point
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
