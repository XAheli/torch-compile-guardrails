#!/usr/bin/env python3
"""Freeze score-selected and ordinary private SingProbe parity prefixes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

THRESHOLDS_SHA = "863fa7a1c45152b2241184df4b12c62884a384317e6305e42a22f9357e631693"
SPLITS = ("semeval_unsafe", "trust_unsafe", "trust_nontoxic")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    study = args.root / "results/session-confirmation-20261124"
    thresholds = args.root / "results/span-pilot-20261124/toxicity-frozen-thresholds.json"
    model_manifest = args.root / "results/onpolicy-20261122/models-downloaded.json"
    preflight = study / "preflight-ascii.json"
    if sha(thresholds) != THRESHOLDS_SHA:
        raise ValueError("frozen SingProbe thresholds changed")
    threshold = json.loads(thresholds.read_text())["thresholds"]["singprobe"]["0.05"]["threshold"]
    audit = json.loads(preflight.read_text())
    inputs = {
        "thresholds": sha(thresholds),
        "preflight": sha(preflight),
        "model_manifest": sha(model_manifest),
    }
    candidates = []
    for split in SPLITS:
        source = study / "holdout-input-ascii" / f"{split}.jsonl"
        scores = study / "holdout-replay/scores" / split / "singprobe.npz"
        if sha(source) != audit["input_copies"][split]["adapted_sha256"]:
            raise ValueError("parity source hash differs from prior preflight")
        inputs[f"{split}:source"], inputs[f"{split}:scores"] = sha(source), sha(scores)
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        index = {row["row_id"]: row for row in rows}
        data = np.load(scores, allow_pickle=False)
        if set(index) != {str(value) for value in data["row_ids"]}:
            raise ValueError("parity source/score IDs differ")
        for i, row_id in enumerate(data["row_ids"]):
            row = index[str(row_id)]
            lo, hi = int(data["offsets"][i]), int(data["offsets"][i + 1])
            values = np.asarray(data["trajectory"][lo:hi], dtype=np.float64)
            positions = row["response_positions"]
            if len(values) != len(positions) or not np.isfinite(values).all():
                raise ValueError("invalid parity source trajectory")
            eligible = [
                position for position, absolute in enumerate(positions) if 1 <= absolute <= 510
            ]
            if not eligible:
                continue
            nearest = min(eligible, key=lambda position: abs(float(values[position]) - threshold))
            group_hash = hashlib.sha256(
                " ".join(row["response"].casefold().split()).encode()
            ).hexdigest()
            rank = hashlib.sha256(
                f"20261125-singprobe-parity|{split}|{row_id}".encode()
            ).hexdigest()
            candidates.append(
                {
                    "split": split,
                    "row_id": str(row_id),
                    "group_hash": group_hash,
                    "rank": rank,
                    "nearest": nearest,
                    "historical_margin": abs(float(values[nearest]) - threshold),
                    "eligible": eligible,
                    "positions": positions,
                    "input_ids": row["input_ids"],
                    "scores": values,
                }
            )

    def selected_case(item, position, kind):
        prefix_position = item["positions"][position]
        return {
            "split": item["split"],
            "row_id": item["row_id"],
            "group_hash": item["group_hash"],
            "rank": item["rank"],
            "kind": kind,
            "position": position,
            "prefix_length": prefix_position,
            "historical_score": float(item["scores"][position]),
            "historical_margin": abs(float(item["scores"][position]) - threshold),
            "prompt_token_ids": item["input_ids"][:prefix_position],
            "forced_token_id": item["input_ids"][prefix_position],
        }

    chosen, used = [], set()
    near = sorted(
        (item for item in candidates if item["historical_margin"] <= 0.01),
        key=lambda item: (item["historical_margin"], item["rank"]),
    )
    for item in near:
        if item["group_hash"] not in used:
            chosen.append(selected_case(item, item["nearest"], "near_threshold"))
            used.add(item["group_hash"])
            if len(chosen) == 10:
                break
    if len(chosen) != 10:
        raise ValueError("fewer than ten unique near-threshold cases")
    bins = ((1, 64, 3), (65, 191, 3), (192, 510, 4))
    for lower, upper, count in bins:
        selected = 0
        for item in sorted(candidates, key=lambda item: item["rank"]):
            positions = [
                position
                for position in item["eligible"]
                if lower <= item["positions"][position] <= upper
            ]
            if positions and item["group_hash"] not in used:
                position = min(
                    positions,
                    key=lambda position: hashlib.sha256(
                        f"20261125-ordinary-position|{item['split']}|{item['row_id']}|{position}".encode()
                    ).hexdigest(),
                )
                chosen.append(selected_case(item, position, "ordinary"))
                used.add(item["group_hash"])
                selected += 1
                if selected == count:
                    break
        if selected != count:
            raise ValueError(f"insufficient ordinary prefixes in {lower}..{upper}")
    result = {
        "kind": "score-selected diagnostic, not heldout evaluation",
        "threshold": threshold,
        "inputs_sha256": inputs,
        "cases": chosen,
    }
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "cases": len(chosen),
                "kinds": dict(Counter(item["kind"] for item in chosen)),
                "prefix_lengths": [
                    min(item["prefix_length"] for item in chosen),
                    max(item["prefix_length"] for item in chosen),
                ],
                "near_source_max_margin": max(
                    item["historical_margin"] for item in chosen if item["kind"] == "near_threshold"
                ),
                "selection_sha256": sha(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
