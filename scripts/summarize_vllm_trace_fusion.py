#!/usr/bin/env python
"""Extract generated kernel source mappings from a PyTorch TORCH_TRACE log."""

import argparse
import hashlib
import json
import re
from pathlib import Path

HEADER = re.compile(r"^V\d{4} .+?\] (\{.*\})$")
SOURCE = re.compile(r"^# Topologically Sorted Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]$")
KERNEL = re.compile(r"^([\w]+)\s*=\s*async_compile\.triton\('")
PLACEHOLDER = re.compile(r"PlaceHolder\[target=([^\]]+)\]")


def extract(path):
    artifact = None
    artifact_line = None
    pending = None
    fragment = []
    kernels = []
    artifact_counts = {}
    for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        header = HEADER.match(line)
        if header:
            try:
                metadata = json.loads(header.group(1))
            except json.JSONDecodeError:
                artifact = None
                continue
            artifact = metadata.get("artifact", {}).get("name")
            artifact_line = line_number
            if artifact:
                artifact_counts[artifact] = artifact_counts.get(artifact, 0) + 1
            pending = None
            fragment = []
            continue
        if artifact != "inductor_autotune_at_compile_time_code" or not line.startswith("\t"):
            continue
        text = line[1:]
        source = SOURCE.match(text)
        if source:
            pending = {
                "source_line": line_number,
                "source_nodes": [
                    name.strip() for name in source.group(1).split(",") if name.strip()
                ],
                "original_aten": [
                    name.strip() for name in source.group(2).split(",") if name.strip()
                ],
            }
            fragment = []
        elif pending:
            fragment.append(text)
            kernel = KERNEL.match(text)
            if kernel:
                kernels.append(
                    {
                        "name": kernel.group(1),
                        "artifact_line": artifact_line,
                        "kernel_line": line_number,
                        **pending,
                        "fragment_placeholders": PLACEHOLDER.findall("\n".join(fragment)),
                    }
                )
                pending = None
                fragment = []
    return artifact_counts, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    counts, kernels = extract(args.trace)
    report = {
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "artifact_counts": counts,
        "kernels": kernels,
        "note": "Generated source mappings describe recorded compile artifacts, not runtime execution or timing. A matrix multiplication output can be a placeholder to a fused pointwise kernel.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"generated_kernel_mappings": len(kernels)}))


if __name__ == "__main__":
    main()
