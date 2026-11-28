#!/usr/bin/env python3
"""Recount a finished replay on the PVC without exporting trajectories."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--auditor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = args.run / "wildguard/summary.json"
    trajectories = args.run / "wildguard/private-trajectories.json"
    selection = args.run / "wildguard-selection.json"
    audit = runpy.run_path(str(args.auditor))["audit"]
    result = audit(summary, trajectories, selection)
    result["input_sha256"] = {
        "summary": digest(summary),
        "trajectories": digest(trajectories),
        "selection": digest(selection),
        "auditor": digest(args.auditor),
    }
    result["scope"] = (
        "Recounts saved scores and argmax outputs; does not independently rerun the model."
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
