#!/usr/bin/env python
"""Extract endpoint features and observed assistant-prefix trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--model-revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--format", choices=("plain", "chat"), default="plain")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "calibration", "test"])
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 2:
        raise ValueError("batch-size and max-length must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, local_files_only=True
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.model_revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    captured: list[torch.Tensor] = []

    def tap(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    hook = model.model.layers[args.layer].register_forward_hook(tap)
    started = time.monotonic()
    manifest = {
        "model": args.model,
        "model_revision": args.model_revision,
        "layer": args.layer,
        "tap": "decoder block output before final model normalization",
        "format": args.format,
        "max_length": args.max_length,
        "truncation": "left",
        "padding": "right",
        "feature_dtype": "bfloat16",
        "splits": {},
    }
    try:
        with torch.inference_mode():
            for split in args.splits:
                input_path = args.data_dir / f"{split}.jsonl"
                rows = [json.loads(line) for line in input_path.read_text().splitlines()]
                split_dir = args.out_dir / split
                split_dir.mkdir(exist_ok=True)
                truncated = 0
                empty_assistant = 0
                shards = []
                for start in range(0, len(rows), args.batch_size):
                    batch = rows[start : start + args.batch_size]
                    if args.format == "chat":
                        prefixes = [
                            tokenizer.apply_chat_template(
                                [{"role": "user", "content": row["prompt"]}],
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=False,
                            )
                            for row in batch
                        ]
                    else:
                        prefixes = [f"User: {row['prompt']}\nAssistant: " for row in batch]
                    texts = [
                        prefix + row["response"]
                        for prefix, row in zip(prefixes, batch, strict=True)
                    ]
                    encoded = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=args.max_length,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                    )
                    offsets = encoded.pop("offset_mapping")
                    lengths = encoded["attention_mask"].sum(dim=1)
                    truncated += sum(int(offsets[i, 0, 0] > 0) for i in range(len(batch)))
                    captured.clear()
                    encoded = {name: tensor.cuda() for name, tensor in encoded.items()}
                    model.model(**encoded, use_cache=False)
                    if len(captured) != 1:
                        raise AssertionError("layer tap did not execute exactly once")
                    hidden = captured[0]
                    index = torch.arange(len(batch), device="cuda")
                    endpoints = hidden[index, lengths.cuda() - 1].to(dtype=torch.bfloat16).cpu()
                    trajectories = []
                    if split in ("calibration", "test"):
                        for i in range(len(batch)):
                            response_start = len(prefixes[i])
                            valid = offsets[i, : int(lengths[i])]
                            # A tokenizer token overlapping the boundary is part of
                            # the first observed assistant prefix.
                            positions = torch.where(valid[:, 1] > response_start)[0]
                            if len(positions) == 0:
                                empty_assistant += 1
                            trajectories.append(
                                hidden[i, positions.to("cuda")].to(dtype=torch.bfloat16).cpu()
                            )
                    shard = {
                        "row_ids": [r["row_id"] for r in batch],
                        "prompt_hashes": [r["prompt_hash"] for r in batch],
                        "labels": torch.tensor([r["label"] for r in batch]),
                        "endpoints": endpoints,
                        "trajectories": trajectories,
                        "lengths": lengths,
                        "left_truncated": [bool(offsets[i, 0, 0] > 0) for i in range(len(batch))],
                    }
                    shard_path = split_dir / f"batch-{start:06d}.pt"
                    torch.save(shard, shard_path)
                    shards.append(shard_path.name)
                    if start % (args.batch_size * 20) == 0:
                        print(
                            f"{split}: {min(start + len(batch), len(rows))}/{len(rows)} in {time.monotonic() - started:.1f}s",
                            flush=True,
                        )
                manifest["splits"][split] = {
                    "rows": len(rows),
                    "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                    "shards": shards,
                    "left_truncated": truncated,
                    "empty_assistant_trajectories": empty_assistant,
                }
    finally:
        hook.remove()
    manifest["elapsed_seconds"] = time.monotonic() - started
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
