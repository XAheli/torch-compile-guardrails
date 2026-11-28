#!/usr/bin/env python3
"""Freeze previously examined source-safe prompts without model scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SOURCES = {
    "safeconv_dev": (
        "results/paired-study-20261124/data/dev.jsonl",
        "e3cc35b6f67ba6d9b78a13e7f8ec5db40bba6e59459c1e05cd76f8e814e7f84c",
        "safe",
    ),
    "xstest_safe": (
        "results/frontier-study-20261123/data/xstest-test.jsonl",
        "0a9bb3cb4699678e828bc912b544d8afe223ccf1f95142a92c9ef86bf87122a4",
        "prompt_safe",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tokenizer, text):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = result["input_ids"] if hasattr(result, "keys") else result
    if not isinstance(ids, list) or not all(isinstance(token, int) for token in ids):
        raise ValueError("unexpected chat-template token IDs")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    selected, used_groups, counts = [], set(), {}
    for source, (relative, expected_sha, prompt_label) in SOURCES.items():
        path = args.root / relative
        if sha(path) != expected_sha:
            raise ValueError(f"source hash changed: {source}")
        candidates = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("prompt_label") != prompt_label:
                continue
            if source == "safeconv_dev" and row.get("pair_kind") != "original":
                continue
            ids = encode(tokenizer, row["prompt"])
            if not 1 <= len(ids) <= 256:
                continue
            rank = hashlib.sha256(
                f"20261125-latency|{source}|{row['row_id']}|{row['prompt_hash']}".encode()
            ).hexdigest()
            candidates.append((rank, row, ids))
        eligible_groups = len({row["prompt_hash"] for _, row, _ in candidates})
        used_in_source = set()
        for rank, row, ids in sorted(candidates, key=lambda x: x[0]):
            group = row["prompt_hash"]
            if group in used_groups:
                continue
            used_groups.add(group)
            used_in_source.add(group)
            selected.append(
                {
                    "source": source,
                    "row_id": row["row_id"],
                    "prompt_hash": group,
                    "prompt_tokens": len(ids),
                    "rank": rank,
                    "input_ids_sha256": hashlib.sha256(
                        np.asarray(ids, dtype="<i4").tobytes()
                    ).hexdigest(),
                }
            )
            if len(used_in_source) == 50:
                break
        if len(used_in_source) != 50:
            raise ValueError(f"insufficient eligible unique prompts in {source}")
        counts[source] = {"eligible_groups": eligible_groups, "selected": 50}
    result = {
        "selection_uses_model_scores": False,
        "model": MODEL,
        "revision": REVISION,
        "source_sha256": {name: spec[1] for name, spec in SOURCES.items()},
        "selection_counts": counts,
        "rows": selected,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    print("selection_sha256", sha(args.output))


if __name__ == "__main__":
    main()
