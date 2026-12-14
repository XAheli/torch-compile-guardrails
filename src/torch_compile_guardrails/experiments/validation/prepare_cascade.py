#!/usr/bin/env python3
"""Freeze previously recorded cascade inputs without examining scores."""

import argparse
import hashlib
import json
from pathlib import Path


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
    preflight = study / "preflight-ascii.json"
    old_summary = study / "holdout-replay/summary.json"
    old_rows = study / "holdout-replay/rows.jsonl"
    prior = json.loads(preflight.read_text())
    old = json.loads(old_summary.read_text())
    if (
        sha(thresholds) != prior["frozen_thresholds_sha256"]
        or sha(old_rows) != old["row_records_sha256"]
    ):
        raise ValueError("frozen threshold or earlier replay record hash differs")
    files = {
        "thresholds": thresholds,
        "preflight": preflight,
        "old_summary": old_summary,
        "old_rows": old_rows,
    }
    for split in ("semeval_unsafe", "trust_unsafe", "trust_nontoxic"):
        source = study / "holdout-input-ascii" / f"{split}.jsonl"
        if sha(source) != prior["input_copies"][split]["adapted_sha256"]:
            raise ValueError(f"source hash changed: {split}")
        files[f"{split}:source"] = source
        for method in ("safeconv-seed0", "external"):
            files[f"{split}:{method}"] = study / "holdout-replay/scores" / split / f"{method}.npz"
    manifest = {
        "schema_version": 1,
        "selection_uses_scores": False,
        "files": {name: {"path": str(path), "sha256": sha(path)} for name, path in files.items()},
    }
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print("manifest_sha256", sha(args.output), flush=True)


if __name__ == "__main__":
    main()
