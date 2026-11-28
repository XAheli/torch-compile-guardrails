#!/usr/bin/env python3
"""Run configured experiments in a fresh, source-snapshotted directory."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="must not already exist")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != 1 or not isinstance(config.get("stages"), list):
        raise ValueError("unsupported runner configuration")
    repo = Path(__file__).resolve().parent.parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    source.mkdir()
    status = {"status": "preparing", "started_utc": now(), "pid": os.getpid(), "stages": []}
    write_json(output / "status.json", status)
    try:
        write_json(output / "effective-config.json", config)
        inputs = {}
        for name, spec in config.get("inputs", {}).items():
            path = Path(spec["path"]).resolve(strict=True)
            actual = digest(path)
            if actual != spec["sha256"]:
                raise ValueError(f"input hash mismatch: {name}")
            inputs[name] = {"path": str(path), "sha256": actual}
        for relative in config["source_paths"]:
            path = (repo / relative).resolve(strict=True)
            if not path.is_relative_to(repo) or path.is_symlink():
                raise ValueError(f"source path escapes repository: {relative}")
            target = source / path.relative_to(repo)
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(
                    path,
                    target,
                    symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
            else:
                shutil.copy2(path, target)
        if any(path.is_symlink() for path in source.rglob("*")):
            raise ValueError("source snapshots cannot contain symlinks")
        files = sorted(path for path in source.rglob("*") if path.is_file())
        hashes = {str(path.relative_to(source)): digest(path) for path in files}
        try:
            git_head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
            ).strip()
            git_status = subprocess.check_output(
                ["git", "status", "--short", "--untracked-files=no"],
                cwd=repo,
                text=True,
                stderr=subprocess.DEVNULL,
            ).splitlines()
        except (subprocess.CalledProcessError, FileNotFoundError):
            git_head, git_status = None, None
        packages = {}
        for package in ("torch", "transformers", "numpy", "triton"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = None
        write_json(
            output / "provenance.json",
            {
                "git_head": git_head,
                "tracked_status": git_status,
                "runner_sha256": digest(Path(__file__).resolve()),
                "source_sha256": hashes,
                "inputs": inputs,
                "python": sys.version,
                "platform": platform.platform(),
                "packages": packages,
            },
        )

        substitutions = {
            "{python}": sys.executable,
            "{source}": str(source),
            "{output}": str(output),
        }
        substitutions.update({f"{{input:{name}}}": spec["path"] for name, spec in inputs.items()})

        def expand(value):
            for key, replacement in substitutions.items():
                value = value.replace(key, replacement)
            return value

        status["status"] = "running"
        write_json(output / "status.json", status)
        seen = set()
        for stage in config["stages"]:
            name = stage["name"]
            if not name or not name.replace("-", "").replace("_", "").isalnum() or name in seen:
                raise ValueError("stage names must be unique alphanumeric identifiers")
            seen.add(name)
            argv = [expand(value) for value in stage["argv"]]
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env.update({key: expand(value) for key, value in stage.get("env", {}).items()})
            record = {"name": name, "argv": argv, "started_utc": now(), "status": "running"}
            status["stages"].append(record)
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.Popen(
                    argv, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                record["pid"] = process.pid
                write_json(output / "status.json", status)
                record["exit_code"] = process.wait()
            record.update(
                status="completed" if record["exit_code"] == 0 else "failed", ended_utc=now()
            )
            write_json(output / "status.json", status)
            if record["exit_code"]:
                raise RuntimeError(f"stage {name} exited {record['exit_code']}; see its log")
            if any(path.is_symlink() for path in source.rglob("*")):
                raise ValueError(f"stage {name} introduced a source symlink")
            after = {
                str(path.relative_to(source)): digest(path)
                for path in source.rglob("*")
                if path.is_file()
            }
            if after != hashes:
                raise ValueError(f"stage {name} changed the frozen source snapshot")
        status.update(status="completed", ended_utc=now())
        write_json(output / "status.json", status)
    except BaseException as error:
        status.update(status="failed", ended_utc=now(), error=f"{type(error).__name__}: {error}")
        write_json(output / "status.json", status)
        raise


if __name__ == "__main__":
    main()
