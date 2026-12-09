#!/usr/bin/env python
"""Capture a redacted OpenShift and engine manifest for a vLLM campaign."""

import argparse
import json
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--gpu-pod", required=True)
    parser.add_argument("--client-pod", required=True)
    parser.add_argument("--engine-python", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    oc = ["oc", f"--context={args.context}", "-n", args.namespace]

    def call(*command):
        return subprocess.check_output(oc + list(command), text=True).strip()

    def pod_metadata(name):
        pod = json.loads(call("get", "pod", name, "-o", "json"))
        statuses = {c["name"]: c for c in pod.get("status", {}).get("containerStatuses", [])}
        return {
            "name": name,
            "uid": pod["metadata"]["uid"],
            "node": pod["spec"].get("nodeName"),
            "pod_ip": pod.get("status", {}).get("podIP"),
            "containers": [
                {
                    "name": c["name"],
                    "image": c["image"],
                    "image_id": statuses.get(c["name"], {}).get("imageID"),
                    "resources": c.get("resources", {}),
                }
                for c in pod["spec"]["containers"]
            ],
        }

    env_code = """import hashlib, importlib.metadata as m, json, platform, resource, shutil, sys
from pathlib import Path
import torch
names = ['vllm', 'torch', 'triton', 'transformers', 'fastapi', 'uvicorn', 'aiohttp']
packages = {}
for name in names:
    try: packages[name] = m.version(name)
    except m.PackageNotFoundError: packages[name] = None
hashes = {}
for name in sys.argv[3:]:
    h = hashlib.sha256()
    with open(name, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    hashes[name] = h.hexdigest()
model_dir = Path(sys.argv[2])
weights = [{'name': p.name, 'bytes': p.stat().st_size, 'resolved_blob': p.resolve().name}
           for p in sorted(model_dir.glob('*.safetensors'))]
if not weights: raise ValueError('no safetensors model shards found')
print(json.dumps({'python': sys.version, 'platform': platform.platform(),
                  'torch_git': torch.version.git_version, 'cuda_build': torch.version.cuda,
                  'packages': packages, 'workspace_free_bytes': shutil.disk_usage(sys.argv[1]).free,
                  'file_descriptor_limits': resource.getrlimit(resource.RLIMIT_NOFILE),
                  'files_sha256': hashes, 'model_shards': weights, 'time_unix_s': __import__('time').time()}))
"""
    engine = json.loads(
        call(
            "exec",
            args.gpu_pod,
            "--",
            args.engine_python,
            "-c",
            env_code,
            args.workspace,
            args.model_dir,
            *args.file,
        )
    )
    gpu = call(
        "exec",
        args.gpu_pod,
        "--",
        "nvidia-smi",
        "--query-gpu=uuid,name,memory.total,driver_version,mig.mode.current,power.limit",
        "--format=csv,noheader,nounits",
    )

    def clock_bounds(pod):
        samples = []
        for _ in range(3):
            before = time.time()
            observed = float(
                call("exec", pod, "--", "python", "-c", "import time; print(time.time())")
            )
            after = time.time()
            samples.append((after - before, [observed - after, observed - before]))
        return min(samples, key=lambda item: item[0])[1]

    report = {
        "captured_unix_s": time.time(),
        "gpu_pod": pod_metadata(args.gpu_pod),
        "client_pod": pod_metadata(args.client_pod),
        "client_default_file_descriptor_limits": json.loads(
            call(
                "exec",
                args.client_pod,
                "--",
                "python",
                "-c",
                "import json,resource; print(json.dumps(resource.getrlimit(resource.RLIMIT_NOFILE)))",
            )
        ),
        "engine": engine,
        "gpu_csv": gpu,
        "gpu_clock_offset_bounds_s": clock_bounds(args.gpu_pod),
        "client_clock_offset_bounds_s": clock_bounds(args.client_pod),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
