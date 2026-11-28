#!/usr/bin/env python3
"""Record installed versions and relevant runtime settings without secrets."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import torch

ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "HF_HUB_OFFLINE",
    "MAX_JOBS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "TORCH_CUDA_ARCH_LIST",
    "VLLM_ENABLE_TOKEN_PROBE_PREFILL",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    packages = sorted(
        {
            (distribution.metadata.get("Name", "unknown"), distribution.version)
            for distribution in importlib.metadata.distributions()
        }
    )
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            devices.append(
                {
                    "name": torch.cuda.get_device_name(index),
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                    "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                }
            )
    report = {
        "role": args.role,
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "torch_cuda": torch.version.cuda,
        "cuda_devices": devices,
        "installed_distributions": [
            {"name": name, "version": version} for name, version in packages
        ],
        "selected_environment": {name: os.environ.get(name) for name in ENVIRONMENT_KEYS},
        "scope": "Observed after the experiment; versions do not verify package origin, wheel hashes or exact build reproducibility.",
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "role": args.role,
                "installed_distributions": len(packages),
                "cuda_devices": len(devices),
            }
        )
    )


if __name__ == "__main__":
    main()
