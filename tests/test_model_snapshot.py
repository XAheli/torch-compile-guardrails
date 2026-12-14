import fnmatch
import json
import shutil

import pytest

from torch_compile_guardrails.models import snapshot

MODEL_ID = "org/example"
REVISION = "a" * 40


@pytest.fixture
def hub(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    remote.mkdir()
    cache = tmp_path / "models--org--example" / "snapshots" / REVISION
    cache.mkdir(parents=True)
    (cache / "config.json").write_text("{}")
    calls = []

    def cached(repo_id, filename, revision=None):
        assert repo_id == MODEL_ID
        path = cache / filename
        return str(path) if path.is_file() else None

    def download(**kwargs):
        calls.append(kwargs)
        if not kwargs["local_files_only"]:
            for source in remote.rglob("*"):
                if source.is_file():
                    name = source.relative_to(remote).as_posix()
                    allowed = any(
                        fnmatch.fnmatch(name, pattern) for pattern in kwargs["allow_patterns"]
                    )
                    ignored = any(
                        fnmatch.fnmatch(name, pattern)
                        for pattern in kwargs.get("ignore_patterns", ())
                    )
                    if allowed and not ignored:
                        destination = cache / name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, destination)
        return str(cache)

    monkeypatch.setattr(snapshot, "snapshot_download", download)
    monkeypatch.setattr(snapshot, "try_to_load_from_cache", cached)
    return remote, cache, calls


def _index(path, names):
    path.write_text(json.dumps({"weight_map": {f"tensor-{i}": n for i, n in enumerate(names)}}))


def test_safetensors_preferred_without_fetching_duplicate_bin(hub):
    remote, cache, calls = hub
    (remote / "config.json").write_text("{}")
    (remote / "model.safetensors").write_bytes(b"safe")
    (remote / "pytorch_model.bin").write_bytes(b"duplicate")
    result = snapshot.resolve_model_snapshot(MODEL_ID, None, local_files_only=False)
    assert result == snapshot.ModelSnapshot(str(cache), REVISION, True)
    assert (cache / "model.safetensors").is_file()
    assert not (cache / "pytorch_model.bin").exists()
    assert len(calls) == 1
    assert calls[0]["allow_patterns"] == snapshot.MODEL_FILES
    assert calls[0]["ignore_patterns"] == ("pytorch_model*.bin*",)


def test_sharded_safetensors_selected_only_when_complete(hub):
    remote, cache, calls = hub
    names = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    _index(remote / "model.safetensors.index.json", names)
    for name in names:
        (remote / name).write_bytes(b"safe")
    (remote / "pytorch_model.bin").write_bytes(b"duplicate")
    result = snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=False)
    assert result.use_safetensors and result.revision == REVISION
    assert all((cache / name).is_file() for name in names)
    assert not (cache / "pytorch_model.bin").exists() and len(calls) == 1


def test_bin_only_fallback_pins_commit_and_fetches_indexed_shards(hub):
    remote, cache, calls = hub
    names = ("custom-part-1.bin", "custom-part-2.bin")
    _index(remote / "pytorch_model.bin.index.json", names)
    for name in names:
        (remote / name).write_bytes(b"bin")
    (remote / "optimizer.bin").write_bytes(b"unneeded")
    result = snapshot.resolve_model_snapshot(MODEL_ID, None, local_files_only=False)
    assert result == snapshot.ModelSnapshot(str(cache), REVISION, False)
    assert len(calls) == 3
    assert calls[0]["revision"] is None
    assert calls[1]["revision"] == REVISION
    assert calls[1]["allow_patterns"] == ("pytorch_model*.bin*",)
    assert calls[2]["revision"] == REVISION
    assert calls[2]["allow_patterns"] == names
    assert all((cache / name).is_file() for name in names)
    assert not (cache / "optimizer.bin").exists()


def test_unsharded_bin_fallback(hub):
    remote, cache, calls = hub
    (remote / "pytorch_model.bin").write_bytes(b"bin")
    result = snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=False)
    assert not result.use_safetensors
    assert calls[1]["allow_patterns"] == ("pytorch_model*.bin*",)
    assert (cache / "pytorch_model.bin").is_file()


@pytest.mark.parametrize("weight", ["model.safetensors", "pytorch_model.bin"])
def test_offline_uses_complete_cached_checkpoint_without_network(hub, weight):
    _, cache, calls = hub
    (cache / weight).write_bytes(b"cached")
    result = snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert result.use_safetensors == (weight == "model.safetensors")
    assert not calls


def test_offline_incomplete_safetensors_does_not_shadow_complete_bin(hub):
    _, cache, calls = hub
    _index(cache / "model.safetensors.index.json", ["missing.safetensors"])
    (cache / "pytorch_model.bin").write_bytes(b"cached")
    result = snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert not result.use_safetensors
    assert not calls


def test_offline_incomplete_shards_fail_without_network(hub):
    _, cache, calls = hub
    _index(cache / "pytorch_model.bin.index.json", ["missing.bin"])
    with pytest.raises(ValueError, match="no complete"):
        snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert not calls


def test_no_checkpoint_fails_cleanly(hub):
    _, _, calls = hub
    with pytest.raises(ValueError, match="no complete"):
        snapshot.resolve_model_snapshot(MODEL_ID, None, local_files_only=False)
    assert len(calls) == 2


def test_revision_mismatch_fails_before_fallback(hub):
    _, _, calls = hub
    with pytest.raises(ValueError, match="revision does not match"):
        snapshot.resolve_model_snapshot(MODEL_ID, "b" * 40, local_files_only=False)
    assert len(calls) == 1


def test_invalid_index_shard_path_is_rejected(hub):
    remote, _, calls = hub
    _index(remote / "pytorch_model.bin.index.json", ["../outside.bin"])
    with pytest.raises(ValueError, match="invalid model weight index"):
        snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=False)
    assert len(calls) == 2


def test_real_hub_cache_resolution_offline_ignores_unrelated_missing_files(tmp_path, monkeypatch):
    hub_dir = tmp_path / "hub"
    repository = hub_dir / "models--org--example"
    cache = repository / "snapshots" / REVISION
    cache.mkdir(parents=True)
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(REVISION)
    (cache / "config.json").write_text("{}")
    (cache / "model.safetensors").write_bytes(b"cached")
    # A missing alternative bin index or checkpoint is irrelevant.
    monkeypatch.setattr(snapshot.constants, "HF_HUB_CACHE", str(hub_dir))

    def no_download(**_kwargs):
        raise AssertionError("offline resolution must not download")

    monkeypatch.setattr(snapshot, "snapshot_download", no_download)
    result = snapshot.resolve_model_snapshot(MODEL_ID, None, local_files_only=True)
    assert result == snapshot.ModelSnapshot(str(cache), REVISION, True)


def test_offline_missing_config_fails_without_network(hub):
    _, cache, calls = hub
    (cache / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="model config"):
        snapshot.resolve_model_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert not calls


def test_separate_tokenizer_download_excludes_model_weights_and_indices(hub):
    remote, cache, calls = hub
    (remote / "tokenizer.json").write_text("{}")
    (remote / "model.safetensors").write_bytes(b"unneeded")
    (remote / "pytorch_model.bin").write_bytes(b"unneeded")
    (remote / "pytorch_model.bin.index.json").write_text("{}")
    result = snapshot.resolve_tokenizer_snapshot(MODEL_ID, REVISION, local_files_only=False)
    assert result == str(cache) and (cache / "tokenizer.json").is_file()
    assert not (cache / "model.safetensors").exists()
    assert not (cache / "pytorch_model.bin").exists()
    assert not (cache / "pytorch_model.bin.index.json").exists()
    assert calls[0]["allow_patterns"] == snapshot.TOKENIZER_FILES


def test_separate_tokenizer_offline_needs_only_one_cached_tokenizer_file(hub):
    _, cache, calls = hub
    (cache / "tokenizer.json").write_text("{}")
    (cache / "config.json").unlink()
    result = snapshot.resolve_tokenizer_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert result == str(cache)
    assert not calls


@pytest.mark.parametrize("offline", [False, True])
def test_tokenizer_revision_mismatch_is_rejected(hub, offline):
    _, _, _ = hub
    with pytest.raises(ValueError, match="tokenizer revision"):
        snapshot.resolve_tokenizer_snapshot(MODEL_ID, "b" * 40, local_files_only=offline)


def test_separate_tokenizer_offline_missing_cache_fails_without_network(hub):
    _, cache, calls = hub
    (cache / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer files"):
        snapshot.resolve_tokenizer_snapshot(MODEL_ID, REVISION, local_files_only=True)
    assert not calls
