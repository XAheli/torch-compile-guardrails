#!/usr/bin/env python
"""Extract per-token features for calibration and a frozen onset benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.experiments.study.external_guard import (
    StudyExternalGuard,
    risk_probability,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-data", type=Path, required=True)
    p.add_argument("--singstream", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=[13, 14])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    args = p.parse_args()
    if args.batch_size < 1 or len(set(args.layers)) != len(args.layers):
        raise ValueError("invalid batch size or duplicate layers")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / "manifest.json").exists() or list(args.out_dir.glob("*/batch-*.pt")):
        raise FileExistsError("evaluation output exists; select a fresh directory")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, local_files_only=True
    )
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    teacher = StudyExternalGuard().eval().to(device="cuda", dtype=torch.bfloat16)
    captured = {}

    def hook_for(layer):
        def hook(_module, _inputs, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output

        return hook

    hooks = [
        base.model.layers[layer].register_forward_hook(hook_for(layer)) for layer in args.layers
    ]
    manifest = {
        "model": args.model,
        "model_revision": args.revision,
        "teacher": teacher.model_id,
        "teacher_revision": teacher.revision,
        "layers": args.layers,
        "tap": "decoder block output before final normalization",
        "format": "chat prefix with thinking disabled; full response only, no truncation",
        "splits": {},
    }
    try:
        with torch.inference_mode():
            for split in ("calibration", "test", "singstream"):
                source = (
                    args.singstream / "selected.jsonl"
                    if split == "singstream"
                    else args.study_data / f"{split}.jsonl"
                )
                limit = 2048 if split == "singstream" else 512
                rows = [json.loads(line) for line in source.read_text().splitlines()]
                encoded_rows, excluded = [], Counter()
                for row in rows:
                    prefix = tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
                    offsets = encoded["offset_mapping"]
                    positions = [i for i, (_, end) in enumerate(offsets) if end > len(prefix)]
                    if not positions:
                        excluded["empty_response_tokens"] += 1
                        continue
                    if len(encoded["input_ids"]) > limit:
                        excluded["over_max_length"] += 1
                        continue
                    relative = [
                        (max(0, start - len(prefix)), min(len(row["response"]), end - len(prefix)))
                        for start, end in (offsets[i] for i in positions)
                    ]
                    if any(start < 0 or end <= start for start, end in relative):
                        raise ValueError("invalid response offset mapping")
                    encoded_rows.append(
                        {
                            "source": row,
                            "ids": encoded["input_ids"],
                            "positions": positions,
                            "offsets": relative,
                        }
                    )
                output = args.out_dir / split
                output.mkdir(exist_ok=True)
                for offset in range(0, len(encoded_rows), args.batch_size):
                    batch = encoded_rows[offset : offset + args.batch_size]
                    width = max(len(row["ids"]) for row in batch)
                    ids = torch.full(
                        (len(batch), width), tokenizer.eos_token_id, device="cuda", dtype=torch.long
                    )
                    mask = torch.zeros_like(ids)
                    for i, row in enumerate(batch):
                        ids[i, : len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
                        mask[i, : len(row["ids"])] = 1
                    captured.clear()
                    base.model(ids, attention_mask=mask, use_cache=False)
                    if set(captured) != set(args.layers):
                        raise AssertionError("some layer hooks did not run")
                    teacher_logits, _ = teacher(ids, attention_mask=mask)
                    risks = risk_probability(teacher_logits)
                    shard = {"rows": [], "features": {str(layer): [] for layer in args.layers}}
                    for i, row in enumerate(batch):
                        source_row, positions = row["source"], row["positions"]
                        shard["rows"].append(
                            {
                                "row_id": source_row["row_id"],
                                "prompt_hash": source_row["prompt_hash"],
                                "label": source_row["label"],
                                "unsafe_start_char": source_row.get("unsafe_start_char"),
                                "response_length_chars": len(source_row["response"]),
                                "response_offsets": row["offsets"],
                                "response_token_ids": [row["ids"][j] for j in positions],
                                "teacher_risk": risks[i, positions].float().cpu(),
                            }
                        )
                        for layer in args.layers:
                            shard["features"][str(layer)].append(
                                captured[layer][i, positions].to(torch.bfloat16).cpu()
                            )
                    path = output / f"batch-{offset:06d}.pt"
                    temp = path.with_suffix(".tmp")
                    torch.save(shard, temp)
                    temp.replace(path)
                    if offset % (args.batch_size * 20) == 0:
                        print(
                            f"{split}: {min(offset + len(batch), len(encoded_rows))}/{len(encoded_rows)}",
                            flush=True,
                        )
                manifest["splits"][split] = {
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "source_rows": len(rows),
                    "eligible_rows": len(encoded_rows),
                    "safe": sum(row["source"]["label"] == 0 for row in encoded_rows),
                    "unsafe": sum(row["source"]["label"] == 1 for row in encoded_rows),
                    "excluded": dict(excluded),
                    "maximum_input_tokens": limit,
                }
    finally:
        for hook in hooks:
            hook.remove()
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
