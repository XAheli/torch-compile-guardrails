#!/usr/bin/env python3
"""Freeze local patched-engine and released-checkpoint file fingerprints."""

import argparse
import json
from pathlib import Path

from torch_compile_guardrails.experiments.validation.singprobe_fingerprint import fingerprint, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selection = json.loads(args.selection.read_text())
    model_manifest = args.root / "results/onpolicy-20261122/models-downloaded.json"
    if sha(model_manifest) != selection["inputs_sha256"]["model_manifest"]:
        raise ValueError("model manifest changed")
    info = json.loads(model_manifest.read_text())
    result = {
        "selection_sha256": sha(args.selection),
        "model_manifest_sha256": sha(model_manifest),
        "fingerprint": fingerprint(args.root, info),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("fingerprint_manifest_sha256", sha(args.output))


if __name__ == "__main__":
    main()
