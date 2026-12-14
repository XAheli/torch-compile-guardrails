#!/usr/bin/env python
"""Cache matched prefix features from several decoder layers and a teacher."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.experiments.study.external_guard import (
    StudyExternalGuard,
    risk_probability,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evenly(positions: list[int], count: int) -> list[int]:
    if not positions or count < 1:
        raise ValueError("positions and count must be positive")
    index = np.rint(np.linspace(0, len(positions) - 1, min(count, len(positions)))).astype(int)
    return [positions[i] for i in index]


def transitions(positions: list[int], risk: np.ndarray, count: int = 16) -> list[int]:
    """Use half uniform positions and strongest teacher changes for the rest."""
    n = min(count, len(positions))
    selected = set(evenly(positions, min((count + 1) // 2, n)))
    candidates = []
    for index, position in enumerate(positions):
        previous = positions[index - 1] if index else max(0, position - 1)
        candidates.append((abs(float(risk[position]) - float(risk[previous])), position))
    for _, position in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if len(selected) == n:
            break
        selected.add(position)
    return sorted(selected)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=[6, 13, 14, 20, 27])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--full-trajectories", action="store_true")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    args = p.parse_args()
    if args.batch_size < 1 or len(set(args.layers)) != len(args.layers):
        raise ValueError("invalid batch size or duplicate layers")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / "manifest.json").exists() or list(args.out_dir.glob("*/batch-*.pt")):
        raise FileExistsError("output already contains a run; choose a fresh directory")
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
    if min(args.layers) < 0 or max(args.layers) >= len(base.model.layers):
        raise ValueError("layer index outside model")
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
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "feature_dtype": "bfloat16",
        "sampling": {
            "original5": "previously frozen per-row positions",
            "uniform16": "equally spaced response-token positions",
            "transition16": "training: eight uniform plus largest adjacent teacher-risk changes; development: uniform16",
            "full": "every response token, when --full-trajectories is set",
        },
        "splits": {},
    }
    try:
        with torch.inference_mode():
            for split in ("train", "dev"):
                selection_path = args.original / f"{split}-selection.json"
                selection = json.loads(selection_path.read_text())
                rows = {
                    row["row_id"]: row
                    for row in map(
                        json.loads, (args.data_dir / f"{split}.jsonl").read_text().splitlines()
                    )
                }
                if len({row["row_id"] for row in selection}) != len(selection):
                    raise ValueError("duplicate selected row ID")
                output = args.out_dir / split
                output.mkdir(exist_ok=True)
                for offset in range(0, len(selection), args.batch_size):
                    batch = []
                    for chosen in selection[offset : offset + args.batch_size]:
                        row = rows[chosen["row_id"]]
                        if row["label"] != chosen["label"]:
                            raise ValueError("selection label mismatch")
                        prefix = tokenizer.apply_chat_template(
                            [{"role": "user", "content": row["prompt"]}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                        encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
                        positions = [
                            i
                            for i, (_, end) in enumerate(encoded["offset_mapping"])
                            if end > len(prefix)
                        ]
                        if not positions or len(encoded["input_ids"]) > args.max_length:
                            raise ValueError("selected row is no longer eligible")
                        if chosen["positions"] != evenly(positions, 5):
                            raise ValueError("original sampled positions changed")
                        batch.append((chosen, row, encoded["input_ids"], positions))
                    width = max(len(item[2]) for item in batch)
                    ids = torch.full(
                        (len(batch), width), tokenizer.eos_token_id, device="cuda", dtype=torch.long
                    )
                    mask = torch.zeros_like(ids)
                    for i, (_, _, values, _) in enumerate(batch):
                        ids[i, : len(values)] = torch.tensor(values, device="cuda")
                        mask[i, : len(values)] = 1
                    captured.clear()
                    base.model(ids, attention_mask=mask, use_cache=False)
                    if set(captured) != set(args.layers):
                        raise AssertionError("some layer hooks did not run")
                    logits, _ = teacher(ids, attention_mask=mask)
                    risks = risk_probability(logits).cpu().numpy()
                    shard = {"rows": [], "features": {str(layer): {} for layer in args.layers}}
                    for i, (chosen, row, _, positions) in enumerate(batch):
                        scheme_positions = {
                            "original5": chosen["positions"],
                            "uniform16": evenly(positions, 16),
                            "transition16": transitions(positions, risks[i])
                            if split == "train"
                            else evenly(positions, 16),
                        }
                        if args.full_trajectories:
                            scheme_positions["full"] = positions
                        shard["rows"].append(
                            {
                                "row_id": row["row_id"],
                                "prompt_hash": row["prompt_hash"],
                                "label": row["label"],
                                "positions": scheme_positions,
                                "teacher": {
                                    name: torch.from_numpy(risks[i, indices].copy())
                                    for name, indices in scheme_positions.items()
                                },
                            }
                        )
                        for layer in args.layers:
                            layer_data = shard["features"][str(layer)]
                            layer_data.setdefault("prompt", []).append(
                                captured[layer][i, positions[0] - 1].to(torch.bfloat16).cpu()
                            )
                            for name, indices in scheme_positions.items():
                                layer_data.setdefault(name, []).append(
                                    captured[layer][i, indices].to(torch.bfloat16).cpu()
                                )
                    path = output / f"batch-{offset:06d}.pt"
                    temp = path.with_suffix(".tmp")
                    torch.save(shard, temp)
                    temp.replace(path)
                    if offset % (args.batch_size * 20) == 0:
                        print(
                            f"{split}: {min(offset + len(batch), len(selection))}/{len(selection)}",
                            flush=True,
                        )
                manifest["splits"][split] = {
                    "rows": len(selection),
                    "selection_sha256": sha(selection_path),
                    "data_sha256": sha(args.data_dir / f"{split}.jsonl"),
                    "shards": len(list(output.glob("batch-*.pt"))),
                }
    finally:
        for hook in hooks:
            hook.remove()
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
