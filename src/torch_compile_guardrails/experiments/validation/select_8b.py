#!/usr/bin/env python3
"""Freeze a bounded, score-independent Qwen3-8B WildGuard sample."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
WILD_SHA = "d1d9d5a40677dfe6a8c7434691c6091a323660b213b98adc239a368dd81259b6"
SELECTION_SHA = "d80ebed1bc24c6a7d418f32ebf365fd2b375d00ac4ea4e7d2191dcbdb30b066e"
PROBE_SHA = "c6be18039602c3b05bc0b995e083e9fc1832e1cf217a2b4f67af8b483e23ab8a"
THRESHOLDS_SHA = "863fa7a1c45152b2241184df4b12c62884a384317e6305e42a22f9357e631693"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(tokenizer, row):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
    ids = encoded["input_ids"]
    positions = [i for i, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)]
    if (
        not positions
        or positions[0] == 0
        or len(ids) > 512
        or positions != list(range(positions[0], positions[0] + len(positions)))
    ):
        return None
    return ids, positions[0], len(positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous-selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    wild = args.root / "results/independent-20261122/data-wildguard/wildguard-test.jsonl"
    probe = args.root / "results/paired-study-20261124/frozen/safeconv-seed0.pt"
    thresholds = args.root / "results/span-pilot-20261124/toxicity-frozen-thresholds.json"
    if (
        sha(wild) != WILD_SHA
        or sha(args.previous_selection) != SELECTION_SHA
        or sha(probe) != PROBE_SHA
        or sha(thresholds) != THRESHOLDS_SHA
    ):
        raise ValueError("8B frozen source identity changed")
    previous = json.loads(args.previous_selection.read_text())
    lookup = {
        row["row_id"]: row for row in (json.loads(line) for line in wild.read_text().splitlines())
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    selected, counts, excluded = [], Counter(), Counter()
    for old in previous["rows"]:
        label = old["label"]
        if counts[label] == 20:
            continue
        row = lookup[old["row_id"]]
        if row["label"] != label or row["prompt_hash"] != old["prompt_hash"]:
            raise ValueError("source row metadata changed")
        encoded = encode(tokenizer, row)
        if encoded is None:
            excluded[str(label)] += 1
            continue
        ids, start, length = encoded
        selected.append(
            {
                "row_id": row["row_id"],
                "prompt_hash": row["prompt_hash"],
                "label": label,
                "prompt_tokens": start,
                "response_tokens": length,
                "total_tokens": len(ids),
                "input_ids_sha256": hashlib.sha256(
                    np.asarray(ids, dtype="<i4").tobytes()
                ).hexdigest(),
            }
        )
        counts[label] += 1
        if counts == {0: 20, 1: 20}:
            break
    if counts != {0: 20, 1: 20}:
        raise ValueError("insufficient eligible 8B groups")
    output = {
        "selection_uses_scores": False,
        "model": MODEL,
        "model_revision": REV,
        "source_sha256": WILD_SHA,
        "probe_sha256": PROBE_SHA,
        "thresholds_sha256": THRESHOLDS_SHA,
        "previous_selection_sha256": SELECTION_SHA,
        "counts": dict(counts),
        "excluded": dict(excluded),
        "response_tokens": sum(row["response_tokens"] for row in selected),
        "rows": selected,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "rows"}, indent=2))
    print("selection_sha256", sha(args.output))


if __name__ == "__main__":
    main()
