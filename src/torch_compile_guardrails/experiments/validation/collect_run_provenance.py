#!/usr/bin/env python3
"""Recheck frozen run manifests and export hashes, not private inputs."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

SELECTION_FILES = ("selection.json", "private-selection.json", "wildguard-selection.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def collect(root, names=None):
    if names is None:
        names = sorted(
            path.name
            for path in root.iterdir()
            if path.is_dir() and (path / "source-manifest.sha256").is_file()
        )
        if not names:
            raise ValueError("no source manifests found under the run root")
    output = {}
    for name in names:
        run = root / name
        manifest = run / "source-manifest.sha256"
        if not manifest.is_file():
            output[name] = {"status": "missing_manifest"}
            continue
        files, mismatches = {}, []
        for line in manifest.read_text().splitlines():
            expected, relative = line.split("  ", 1)
            path = PurePosixPath(relative)
            if path.is_absolute() or ".." in path.parts or len(expected) != 64 or relative in files:
                raise ValueError(f"invalid manifest entry in {name}")
            files[relative] = expected
            target = run / relative
            if not target.is_file() or digest(target) != expected:
                mismatches.append(relative)
        selection = next(
            (filename for filename in SELECTION_FILES if (run / filename).is_file()), None
        )
        output[name] = {
            "status": "verified" if not mismatches else "mismatch",
            "manifest_sha256": digest(manifest),
            "files": files,
            "mismatches": mismatches,
            "selection_sha256": digest(run / selection)
            if selection and (run / selection).is_file()
            else None,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", help="run directories; default: discover manifests")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runs = collect(args.run_root, args.runs)
    report = {
        "runs": runs,
        "scope": "Source-manifest recount; not independent scientific validation or a clean rebuild.",
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: value["status"] for name, value in runs.items()}, indent=2))
    if any(value["status"] != "verified" for value in runs.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
