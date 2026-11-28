#!/usr/bin/env python
"""Check 0.6B and 4B tokenization on all matched training selections."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ids = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B"]
    revisions = [
        "c1899de289a04d12100db370d81485cdf75e47ca",
        "1cfa9a7208912126459214e8b04321603b3df60c",
    ]
    tokenizers = [
        AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
        for model, revision in zip(ids, revisions, strict=True)
    ]
    summary = {}
    for split in ("train", "dev"):
        chosen_path = args.original / f"{split}-selection.json"
        chosen = json.loads(chosen_path.read_text())
        source = {
            row["row_id"]: row
            for row in map(json.loads, (args.data_dir / f"{split}.jsonl").read_text().splitlines())
        }
        mismatched_ids, mismatched_positions, too_long = [], [], []
        for item in chosen:
            row = source[item["row_id"]]
            encodings, positions = [], []
            for tokenizer in tokenizers:
                prefix = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                encoding = tokenizer(prefix + row["response"], return_offsets_mapping=True)
                response = [
                    i for i, (_, end) in enumerate(encoding["offset_mapping"]) if end > len(prefix)
                ]
                picked = (
                    [
                        response[i]
                        for i in np.rint(
                            np.linspace(0, len(response) - 1, min(5, len(response)))
                        ).astype(int)
                    ]
                    if response
                    else []
                )
                encodings.append(encoding["input_ids"])
                positions.append(picked)
            if encodings[0] != encodings[1]:
                mismatched_ids.append(item["row_id"])
            if positions[0] != item["positions"] or positions[1] != item["positions"]:
                mismatched_positions.append(item["row_id"])
            if any(len(values) > 512 for values in encodings):
                too_long.append(item["row_id"])
        summary[split] = {
            "rows": len(chosen),
            "selection_sha256": hashlib.sha256(chosen_path.read_bytes()).hexdigest(),
            "token_id_mismatches": len(mismatched_ids),
            "position_mismatches": len(mismatched_positions),
            "over_512_tokens": len(too_long),
            "mismatched_row_ids": sorted(set(mismatched_ids + mismatched_positions + too_long)),
        }
    report = {
        "models": ids,
        "revisions": revisions,
        "splits": summary,
        "limitation": "only the matched training and development selections are checked",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
