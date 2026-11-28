"""Identity of the locally patched engine and released probe files."""

import hashlib
from pathlib import Path

FORK_FILES = (
    "vllm/model_executor/models/qwen3.py",
    "vllm/model_executor/models/token_probe/validation.py",
    "vllm/model_executor/models/token_probe/loader.py",
    "vllm/model_executor/models/token_probe/probe_kernels.py",
    "vllm/model_executor/models/token_probe/token_probe.py",
    "vllm/sampling_params.py",
    "vllm/entrypoints/llm.py",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(root, models):
    fork = root / "singprobe-vllm-qwen3-20261122"
    probe_dir = Path(models["inclusionAI/Qwen3-8B-singprobe"]["snapshot_path"])
    probe_files = {
        path.name: sha(path)
        for path in sorted(probe_dir.iterdir())
        if path.is_file() and path.name.endswith((".json", ".py", ".safetensors"))
    }
    if "config.json" not in probe_files or not any(
        name.endswith(".safetensors") for name in probe_files
    ):
        raise ValueError("released probe snapshot is missing its config or weights")
    return {
        "fork_file_sha256": {name: sha(fork / name) for name in FORK_FILES},
        "probe_file_sha256": probe_files,
        "base_config_sha256": sha(Path(models["Qwen/Qwen3-8B"]["snapshot_path"]) / "config.json"),
    }
