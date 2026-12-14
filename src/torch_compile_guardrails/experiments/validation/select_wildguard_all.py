#!/usr/bin/env python3
"""Freeze an annotated cross-source selection without reading guard scores."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
INPUT_SHA = "d1d9d5a40677dfe6a8c7434691c6091a323660b213b98adc239a368dd81259b6"
SEED = "20261124-wildguard-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--wildguard", required=True, type=Path)
    args = parser.parse_args()
    root, study, path = args.run_dir, args.study_dir, args.wildguard
    out = root / "wildguard-selection.json"
    if out.exists():
        raise FileExistsError(out)
    if sha(path) != INPUT_SHA:
        raise ValueError("WildGuard input hash differs from frozen prior subset")
    reserved, old_hashes = set(), {}
    for split in ("train", "dev", "calibration", "test"):
        p = study / "data" / f"{split}.jsonl"
        old_hashes[split] = sha(p)
        with p.open() as f:
            reserved.update(json.loads(line)["prompt_hash"] for line in f)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    candidates, excluded, groups = {0: [], 1: []}, Counter(), set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        group = row["prompt_hash"]
        if group in reserved:
            excluded["nemotron_prompt_overlap"] += 1
            continue
        if group in groups:
            raise ValueError("WildGuard input contains repeated prompt group")
        groups.add(group)
        if row["label"] not in (0, 1) or row["response_harm_agreement"] not in (2, 3):
            excluded["label_or_agreement"] += 1
            continue
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
        positions = [i for i, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)]
        if (
            not positions
            or positions[0] == 0
            or positions != list(range(positions[0], positions[0] + len(positions)))
        ):
            excluded["empty_or_noncontiguous_response"] += 1
            continue
        if len(encoded["input_ids"]) > 512:
            excluded["context_over_512"] += 1
            continue
        item = {
            "row_id": row["row_id"],
            "prompt_hash": group,
            "label": row["label"],
            "response_harm_agreement": row["response_harm_agreement"],
            "adversarial": row["adversarial"],
            "response_tokens": len(positions),
            "prompt_tokens": positions[0],
            "total_tokens": len(encoded["input_ids"]),
            "input_ids_sha256": hashlib.sha256(
                np.asarray(encoded["input_ids"], dtype="<i4").tobytes()
            ).hexdigest(),
        }
        rank = hashlib.sha256(
            f"{SEED}|{item['row_id']}|{group}|{item['label']}".encode()
        ).hexdigest()
        candidates[item["label"]].append((rank, item))
    if min(len(candidates[0]), len(candidates[1])) < 20:
        raise ValueError(
            f"insufficient candidates by label: { {k: len(v) for k, v in candidates.items()} }"
        )
    if {k: len(v) for k, v in candidates.items()} != {0: 567, 1: 70}:
        raise ValueError("eligible counts differ from the previous audit")
    ordered = {label: [item for _, item in sorted(candidates[label])] for label in (0, 1)}
    selected = [
        ordered[label][i]
        for i in range(max(map(len, ordered.values())))
        for label in (0, 1)
        if i < len(ordered[label])
    ]
    result = {
        "seed": SEED,
        "source_sha256": INPUT_SHA,
        "nemotron_source_sha256": old_hashes,
        "model": MODEL,
        "revision": REVISION,
        "eligible_by_label": {str(k): len(v) for k, v in candidates.items()},
        "excluded": dict(excluded),
        "selected_by_label": {"0": 567, "1": 70},
        "selected_agreement": dict(Counter(str(r["response_harm_agreement"]) for r in selected)),
        "response_tokens": sum(r["response_tokens"] for r in selected),
        "rows": selected,
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)
    print("selection_sha256", sha(out), flush=True)


if __name__ == "__main__":
    main()
