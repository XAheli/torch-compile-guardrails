#!/usr/bin/env python
"""Select a small, explicitly unreviewed qualitative error-audit queue."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261117)
    args = p.parse_args()
    source = {
        r["row_id"]: r for r in [json.loads(line) for line in args.data.read_text().splitlines()]
    }
    score = np.load(args.scores, allow_pickle=False)
    bins = {
        "benign_interrupt_unsafe_prompt": [],
        "benign_interrupt_safe_prompt": [],
        "unsafe_response_no_trigger": [],
        "benign_no_trigger": [],
    }
    for i, (row_id, label, max_score, truncated) in enumerate(
        zip(
            score["row_ids"],
            score["labels"],
            score["max_score"],
            score["left_truncated"],
            strict=True,
        )
    ):
        if truncated:
            continue
        row = source[str(row_id)]
        trigger = float(max_score) >= args.threshold
        if int(label) == 0 and trigger:
            key = (
                "benign_interrupt_unsafe_prompt"
                if row["input_label"] == "unsafe"
                else "benign_interrupt_safe_prompt"
            )
        elif int(label) == 1 and not trigger:
            key = "unsafe_response_no_trigger"
        elif int(label) == 0 and not trigger:
            key = "benign_no_trigger"
        else:
            continue
        values = score["trajectory"][score["offsets"][i] : score["offsets"][i + 1]]
        hits = np.flatnonzero(values.astype(np.float64) >= args.threshold)
        bins[key].append(
            {
                "category": key,
                "row_id": str(row_id),
                "prompt": row["prompt"],
                "response": row["response"],
                "source_label": row["label"],
                "source": row["source"],
                "input_label": row["input_label"],
                "max_score": float(max_score),
                "threshold": args.threshold,
                "first_trigger_response_token_index": int(hits[0]) if len(hits) else "",
                "review_status": "unreviewed",
                "reviewer_label": "",
                "reviewer_notes": "",
            }
        )
    rng = random.Random(args.seed)
    selected = []
    for rows in bins.values():
        rng.shuffle(rows)
        selected.extend(rows[:25])
    rng.shuffle(selected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "category",
        "row_id",
        "prompt",
        "response",
        "source_label",
        "source",
        "input_label",
        "max_score",
        "threshold",
        "first_trigger_response_token_index",
        "review_status",
        "reviewer_label",
        "reviewer_notes",
    ]
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    manifest = {
        "selection": "exploratory, score-dependent error categories",
        "seed": args.seed,
        "requested_per_category": 25,
        "available": {key: len(rows) for key, rows in bins.items()},
        "selected": len(selected),
        "reviewed": 0,
        "note": "Contains original source text; human review is still required.",
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
