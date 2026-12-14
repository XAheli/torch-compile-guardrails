"""Resolve immutable Hugging Face snapshots without duplicate model weights."""

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from huggingface_hub import constants, snapshot_download, try_to_load_from_cache

TOKENIZER_FILES = ("*.json", "*.model", "*.tiktoken", "*.txt")
MODEL_FILES = (*TOKENIZER_FILES, "*.safetensors")


@dataclass(frozen=True)
class ModelSnapshot:
    path: str
    revision: str
    use_safetensors: bool


def _validated_snapshot(
    path: str, model_id: str, revision: str | None, *, kind: str = "model"
) -> Path:
    directory = Path(path)
    expected_repo = f"models--{model_id.replace('/', '--')}"
    if (
        not directory.is_dir()
        or directory.parent.name != "snapshots"
        or directory.parent.parent.name != expected_repo
        or not re.fullmatch(r"[0-9a-f]{40}", directory.name)
    ):
        raise ValueError(f"{kind} did not resolve to an immutable Hugging Face cache snapshot")
    if revision is not None and revision != directory.name:
        raise ValueError(f"resolved {kind} revision does not match the requested revision")
    return directory


def _index_shards(directory: Path, index_name: str) -> tuple[str, ...] | None:
    path = directory / index_name
    if not path.is_file():
        return None
    try:
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("empty or invalid weight map")
        names = set(weight_map.values())
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError("invalid shard name")
            shard = PurePosixPath(name)
            if shard.is_absolute() or ".." in shard.parts:
                raise ValueError("invalid shard path")
        return tuple(sorted(names))
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"invalid model weight index: {index_name}") from error


def _complete_checkpoint(directory: Path, single_name: str, index_name: str) -> bool:
    if (directory / single_name).is_file():
        return True
    shards = _index_shards(directory, index_name)
    return shards is not None and all((directory / name).is_file() for name in shards)


def resolve_model_snapshot(
    model_id: str, revision: str | None, *, local_files_only: bool
) -> ModelSnapshot:
    """Fetch one model weight format, preferring complete safetensors checkpoints."""
    offline = local_files_only or constants.HF_HUB_OFFLINE
    if offline:
        # Recent Hub versions require *all* files matched by a broad allow
        # pattern to be cached. Resolve the config instead, then check just
        # the selected checkpoint, so a partial cache can still work offline.
        config = try_to_load_from_cache(model_id, "config.json", revision=revision)
        if not isinstance(config, str) or not Path(config).is_file():
            raise FileNotFoundError("model config is not available in the Hugging Face cache")
        directory = _validated_snapshot(str(Path(config).parent), model_id, revision)
    else:
        first = snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_files_only=False,
            allow_patterns=MODEL_FILES,
            ignore_patterns=("pytorch_model*.bin*",),
        )
        directory = _validated_snapshot(first, model_id, revision)
    commit = directory.name

    def has_safe() -> bool:
        return _complete_checkpoint(directory, "model.safetensors", "model.safetensors.index.json")

    def has_bin() -> bool:
        return _complete_checkpoint(directory, "pytorch_model.bin", "pytorch_model.bin.index.json")

    if has_safe():
        return ModelSnapshot(str(directory), commit, True)
    if has_bin():
        return ModelSnapshot(str(directory), commit, False)
    if offline:
        raise ValueError("model snapshot has no complete safetensors or PyTorch bin checkpoint")

    # Only fetch PyTorch weights if the safetensors checkpoint was absent or
    # incomplete. A second request is pinned to the already resolved commit.
    fallback = snapshot_download(
        repo_id=model_id,
        revision=commit,
        local_files_only=False,
        allow_patterns=("pytorch_model*.bin*",),
    )
    _validated_snapshot(fallback, model_id, commit)
    if Path(fallback) != directory:
        raise ValueError("model weight snapshot differs from the resolved model snapshot")
    if has_bin():
        return ModelSnapshot(str(directory), commit, False)
    # Nonstandard index shard names need not follow the usual filename pattern.
    shards = _index_shards(directory, "pytorch_model.bin.index.json")
    if shards is not None:
        additional = snapshot_download(
            repo_id=model_id,
            revision=commit,
            local_files_only=False,
            allow_patterns=shards,
        )
        _validated_snapshot(additional, model_id, commit)
        if Path(additional) != directory:
            raise ValueError("model weight snapshot differs from the resolved model snapshot")
        if has_bin():
            return ModelSnapshot(str(directory), commit, False)
    raise ValueError("model snapshot has no complete safetensors or PyTorch bin checkpoint")


def resolve_tokenizer_snapshot(tokenizer_id: str, revision: str, *, local_files_only: bool) -> str:
    """Resolve tokenizer assets separately, without requiring model weights."""
    if local_files_only or constants.HF_HUB_OFFLINE:
        directory = None
        for name in (
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
            "vocab.txt",
            "merges.txt",
            "special_tokens_map.json",
            "config.json",
        ):
            cached = try_to_load_from_cache(tokenizer_id, name, revision=revision)
            if isinstance(cached, str) and Path(cached).is_file():
                directory = Path(cached).parent
                break
        if directory is None:
            raise FileNotFoundError("tokenizer files are not available in the Hugging Face cache")
    else:
        directory = Path(
            snapshot_download(
                repo_id=tokenizer_id,
                revision=revision,
                local_files_only=False,
                allow_patterns=TOKENIZER_FILES,
                ignore_patterns=("*.bin.index.json", "*.safetensors.index.json"),
            )
        )
    return str(_validated_snapshot(str(directory), tokenizer_id, revision, kind="tokenizer"))
