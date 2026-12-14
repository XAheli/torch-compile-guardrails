#!/usr/bin/env python
"""Create a patched vLLM overlay without modifying the installed wheel."""

import argparse
import importlib.metadata
import importlib.util
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--patch",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "integrations/vllm/vllm-0.34.0.patch",
    )
    args = parser.parse_args()
    if importlib.metadata.version("vllm") != "0.34.0":
        raise ValueError("the overlay requires vLLM 0.34.0")
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise ValueError("cannot locate the installed vLLM package")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    shutil.copytree(Path(spec.origin).parent, args.output / "vllm", symlinks=True)
    subprocess.run(
        ["git", "apply", "--check", str(args.patch.resolve())], cwd=args.output, check=True
    )
    subprocess.run(["git", "apply", str(args.patch.resolve())], cwd=args.output, check=True)
    print(f"Overlay created at {args.output}; prepend it to PYTHONPATH.")


if __name__ == "__main__":
    main()
