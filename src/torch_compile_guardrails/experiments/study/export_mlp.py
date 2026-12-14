#!/usr/bin/env python
"""Bind a frozen selected MLP checkpoint to its source model revision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--features-manifest", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("export already exists")
    selection = json.loads(args.selection.read_text())
    spec = next(item for item in selection["models"] if item["name"] == args.name)
    source = Path(spec["path"])
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != spec["sha256"]:
        raise ValueError("selected source checkpoint hash changed")
    data = torch.load(source, map_location="cpu", weights_only=True)
    metadata = dict(data["metadata"])
    if (
        not metadata.get("hidden")
        or metadata.get("architecture")
        or metadata.get("layers", [metadata["layer"]]) != [metadata["layer"]]
    ):
        raise ValueError("selected checkpoint is not a single-layer MLP")
    feature_manifest = json.loads(args.features_manifest.read_text())
    metadata.update(
        {
            "model_id": feature_manifest["model"],
            "model_revision": feature_manifest["model_revision"],
            "source_checkpoint_sha256": source_hash,
        }
    )
    data["metadata"] = metadata
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    print(
        json.dumps(
            {
                "model": metadata["model_id"],
                "revision": metadata["model_revision"],
                "layer": metadata["layer"],
                "source_sha256": source_hash,
                "export_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
