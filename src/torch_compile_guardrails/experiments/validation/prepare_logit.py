#!/usr/bin/env python3
"""Freeze score-independent calibration and WildGuard subset identities."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

CAL_SHA = "a94e613d4d8f4492fe8f5d4d589a09ec27ec4538bb1707ddc6500101b81d4b8e"
WILD_SHA = "d80ebed1bc24c6a7d418f32ebf365fd2b375d00ac4ea4e7d2191dcbdb30b066e"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-selection", required=True, type=Path)
    parser.add_argument("--wild-selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.calibration_selection) != CAL_SHA or sha(args.wild_selection) != WILD_SHA:
        raise ValueError("original selections changed")
    calibration = json.loads(args.calibration_selection.read_text())
    wild = json.loads(args.wild_selection.read_text())
    selected = wild["rows"][:120]
    if (
        len(calibration["rows"]) != 493
        or calibration["groups"] != 475
        or Counter(row["label"] for row in selected) != {0: 60, 1: 60}
        or len({row["prompt_hash"] for row in selected}) != 120
    ):
        raise ValueError("frozen group counts changed")
    manifest = {
        "selection_uses_scores": False,
        "calibration_selection_sha256": CAL_SHA,
        "wild_selection_sha256": WILD_SHA,
        "model": wild["model"],
        "model_revision": wild["revision"],
        "calibration_source_sha256": calibration["source_sha256"],
        "wild_source_sha256": wild["source_sha256"],
        "calibration_rows": calibration["rows"],
        "wild_rows": selected,
    }
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "calibration_responses": 493,
                "calibration_groups": 475,
                "wild_responses": 120,
                "wild_labels": {"0": 60, "1": 60},
                "manifest_sha256": sha(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
