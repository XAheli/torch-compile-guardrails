#!/usr/bin/env python3
"""Freeze calibration rows and token identities without reading scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from torch_compile_guardrails.experiments.validation.replay_labeled import MODEL, REVISION, sha256

DATA_SHA = "d76eb29c98f70ff583661af53b3d54e3d59015123862bd41c44cb7c888207abf"
ARCHIVE_SHA = "92e57cc0b8278c510c9a2c1c6e736c37ca584281284cb485a78bcca7db512ff5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    source = args.study / "data/calibration.jsonl"
    archive = args.study / "evaluation-chat/probes-chat-probe-seed-0-calibration-scores.npz"
    output = args.run / "selection.json"
    if output.exists():
        raise FileExistsError(output)
    if sha256(source) != DATA_SHA or sha256(archive) != ARCHIVE_SHA:
        raise ValueError("calibration source or archive changed")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    lookup = {row["row_id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate calibration source row ID")
    data = np.load(archive, allow_pickle=False)
    indices = np.flatnonzero((data["labels"] == 0) & ~data["left_truncated"])
    if len(indices) != 493:
        raise ValueError("full-context benign calibration count changed")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    selected, groups = [], set()
    for index in indices:
        row_id, group = str(data["row_ids"][index]), str(data["groups"][index])
        row = lookup[row_id]
        if row["label"] != 0 or row["prompt_hash"] != group:
            raise ValueError("calibration row or group identity mismatch")
        groups.add(group)
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
        positions = [i for i, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)]
        ids = encoded["input_ids"]
        expected = int(data["offsets"][index + 1] - data["offsets"][index])
        if (
            not positions
            or positions[0] == 0
            or len(ids) > 512
            or len(positions) != expected
            or positions != list(range(positions[0], positions[0] + len(positions)))
        ):
            raise ValueError("calibration token alignment or truncation changed")
        selected.append(
            {
                "row_id": row_id,
                "prompt_hash": group,
                "label": 0,
                "prompt_tokens": positions[0],
                "response_tokens": len(positions),
                "total_tokens": len(ids),
                "input_ids_sha256": hashlib.sha256(
                    np.asarray(ids, dtype="<i4").tobytes()
                ).hexdigest(),
                "rank": hashlib.sha256(
                    f"20261125-calibration|{row_id}|{group}".encode()
                ).hexdigest(),
            }
        )
    selected.sort(key=lambda item: item["rank"])
    manifest = {
        "selection_uses_scores": False,
        "source_sha256": DATA_SHA,
        "archive_sha256": ARCHIVE_SHA,
        "model": MODEL,
        "model_revision": REVISION,
        "responses": len(selected),
        "groups": len(groups),
        "response_tokens": sum(row["response_tokens"] for row in selected),
        "rows": selected,
    }
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "rows"}, indent=2))
    print("selection_sha256", sha256(output))


if __name__ == "__main__":
    main()
