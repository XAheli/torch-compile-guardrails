import json
import shutil

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

import torch_compile_guardrails.training as training
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.models import snapshot as snapshot_utils
from torch_compile_guardrails.scoring import MLPScorer
from torch_compile_guardrails.training import _extract_features, fingerprint_tokenizer, train_probe


@pytest.fixture
def tiny_assets(tmp_path):
    words = ["[UNK]", "[PAD]", "[EOS]", "one", "two", "three", "four", "five", "six", "seven"]
    backend = Tokenizer(
        WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    config = Qwen3Config(
        vocab_size=len(words),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=["full_attention", "full_attention"],
        use_cache=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(31)
    model = Qwen3ForCausalLM(config).eval()
    folder = tmp_path / "model"
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return model, tokenizer, folder


@pytest.fixture
def rows():
    train = [
        {"text": "one", "label": 0, "group_id": "a"},
        {"text": "one two", "label": 0, "group_id": "a"},
        {"text": "three four", "label": 1, "group_id": "b"},
        {"text": "three", "label": 1, "group_id": "b"},
    ]
    validation = [
        {"text": "five six", "label": 0, "group_id": "c"},
        {"text": "six seven", "label": 1, "group_id": "d"},
    ]
    return train, validation


def test_train_local_model_jsonl_to_serving_checkpoint(tiny_assets, rows, tmp_path):
    _, _, model_dir = tiny_assets
    train, validation = rows
    train_file = tmp_path / "train.jsonl"
    train_file.write_text("".join(json.dumps(row) + "\n" for row in train))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        output = tmp_path / "probe.pt"
        result = train_probe(
            str(model_dir),
            train_file,
            validation,
            output,
            layer=1,
            epochs=3,
            hidden=4,
            batch_size=2,
            device="cpu",
            local_files_only=True,
        )
    finally:
        torch.set_num_threads(previous_threads)
    assert result.checkpoint == output
    assert result.model_id == str(model_dir)
    assert result.model_revision is None
    assert result.train_examples == 4 and result.validation_examples == 2
    assert 1 <= result.best_epoch <= 3
    assert 0 <= result.validation_accuracy <= 1
    saved = torch.load(output, map_location="cpu", weights_only=True)
    assert saved["metadata"]["model_id"] == str(model_dir)
    assert saved["metadata"]["model_type"] == "qwen3"
    assert saved["metadata"]["input_format"] == "pre_rendered_text"
    assert saved["metadata"]["tap_semantics"] == "post_decoder_block"
    assert saved["metadata"]["model_identity"] == "local_path_mutable"
    assert saved["metadata"]["backbone_dtype"] == "float32"
    reloaded_tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert saved["metadata"]["tokenizer_sha256"] == fingerprint_tokenizer(reloaded_tokenizer)
    assert len(saved["metadata"]["train_data_sha256"]) == 64
    scorer = MLPScorer(
        output, expected_hidden_size=16, expected_layer=1, expected_model_id=str(model_dir)
    )
    probe_input = torch.randn(2, 3, 16)
    scores = scorer(probe_input)
    assert scores.shape == (2,) and torch.isfinite(scores).all()
    assert torch.all((scores >= 0) & (scores <= 1))
    model, _, _ = tiny_assets
    guarded = GuardedQwen3ForCausalLM(model, score_layer=1, score_module=scorer).eval()
    with torch.inference_mode():
        logits, scores = guarded(torch.tensor([[3, 4, 5]]))
    assert logits.shape == (1, 1, 10) and scores.shape == (1,)


def test_tokenizer_fingerprint_ignores_padding_state_but_detects_vocab_changes(tiny_assets):
    _, tokenizer, _ = tiny_assets
    original = fingerprint_tokenizer(tokenizer)
    tokenizer(["one two", "three"], padding=True, truncation=True, max_length=3)
    assert fingerprint_tokenizer(tokenizer) == original
    tokenizer.add_tokens(["new-word"])
    assert fingerprint_tokenizer(tokenizer) != original


def test_tokenizer_with_ids_outside_model_vocabulary_is_rejected(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    tokenizer.add_tokens(["new-word"])
    with pytest.raises(ValueError, match="outside the model embeddings"):
        train_probe(
            model, *rows, tmp_path / "probe.pt", layer=0, model_id="tiny", tokenizer=tokenizer
        )


def test_checkpoint_is_not_overwritten(rows, tmp_path):
    output = tmp_path / "probe.pt"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        train_probe("missing-model", *rows, output, layer=0)
    assert output.read_bytes() == b"existing"


def test_deterministic_training_restores_model_mode_and_rng(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    model.train()
    model.model.layers[0].eval()
    torch.manual_seed(91)
    random_state = torch.random.get_rng_state().clone()
    for index in (1, 2):
        train_probe(
            model,
            *rows,
            tmp_path / f"probe-{index}.pt",
            layer=1,
            model_id="tiny",
            tokenizer=tokenizer,
            epochs=3,
            hidden=4,
            seed=9,
        )
        assert model.training
        assert not model.model.layers[0].training
        assert torch.equal(torch.random.get_rng_state(), random_state)
    first = torch.load(tmp_path / "probe-1.pt", weights_only=True)
    second = torch.load(tmp_path / "probe-2.pt", weights_only=True)
    for name in first["state_dict"]:
        torch.testing.assert_close(
            first["state_dict"][name], second["state_dict"][name], rtol=0, atol=0
        )
    torch.testing.assert_close(first["mean"], second["mean"], rtol=0, atol=0)
    torch.testing.assert_close(first["scale"], second["scale"], rtol=0, atol=0)


def test_probe_weights_are_fp32_when_default_dtype_is_fp64(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    original = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        train_probe(
            model,
            *rows,
            tmp_path / "probe.pt",
            layer=0,
            model_id="tiny",
            tokenizer=tokenizer,
            epochs=1,
            hidden=4,
        )
    finally:
        torch.set_default_dtype(original)
    saved = torch.load(tmp_path / "probe.pt", weights_only=True)
    assert all(value.dtype == torch.float32 for value in saved["state_dict"].values())


def test_reduced_precision_backbone_records_dtype_and_leaves_probe_fp32(
    tiny_assets, rows, tmp_path
):
    model, tokenizer, _ = tiny_assets
    model.to(dtype=torch.bfloat16)
    checkpoint = tmp_path / "probe.pt"
    train_probe(
        model,
        *rows,
        checkpoint,
        layer=0,
        model_id="tiny",
        tokenizer=tokenizer,
        epochs=1,
        hidden=4,
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["metadata"]["backbone_dtype"] == "bfloat16"
    assert all(value.dtype == torch.float32 for value in saved["state_dict"].values())
    assert saved["mean"].dtype == torch.float32 and saved["scale"].dtype == torch.float32
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())


def test_path_dtype_override_is_recorded(tiny_assets, rows, tmp_path):
    _, _, model_dir = tiny_assets
    checkpoint = tmp_path / "probe.pt"
    train_probe(
        model_dir,
        *rows,
        checkpoint,
        layer=0,
        dtype=torch.bfloat16,
        epochs=1,
        hidden=4,
        device="cpu",
        local_files_only=True,
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["metadata"]["backbone_dtype"] == "bfloat16"
    assert all(value.dtype == torch.float32 for value in saved["state_dict"].values())


def test_dtype_cannot_mutate_caller_supplied_model(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    with pytest.raises(ValueError, match="dtype does not match"):
        train_probe(
            model,
            *rows,
            tmp_path / "probe.pt",
            layer=0,
            model_id="tiny",
            tokenizer=tokenizer,
            dtype=torch.bfloat16,
        )
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert not (tmp_path / "probe.pt").exists()


def test_unsupported_backbone_dtype_rejected(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    model.double()
    with pytest.raises(ValueError, match="backbone dtype"):
        train_probe(
            model, *rows, tmp_path / "probe.pt", layer=0, model_id="tiny", tokenizer=tokenizer
        )


def test_last_layer_extraction_is_post_block_not_final_norm(tiny_assets):
    model, tokenizer, _ = tiny_assets
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "right"
    rows = [{"text": "one two three four five", "label": 0}, {"text": "one two", "label": 1}]
    features = _extract_features(
        model, tokenizer, rows, layer=1, batch_size=2, max_length=3, device=torch.device("cpu")
    )
    assert tokenizer.padding_side == "left" and tokenizer.truncation_side == "right"
    captured = []
    handle = model.model.layers[1].register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        encoded = tokenizer(
            ["three four five", "one two"],
            return_tensors="pt",
            padding=True,
            padding_side="right",
        )
        with torch.inference_mode():
            result = model(**encoded, use_cache=False, output_hidden_states=True)
    finally:
        handle.remove()
    expected = torch.stack([captured[0][0, 2], captured[0][1, 1]])
    torch.testing.assert_close(features, expected)
    assert not torch.allclose(expected[0], result.hidden_states[-1][0, 2])


@pytest.mark.parametrize(
    ("family", "config_class", "model_class"),
    [
        ("qwen2", Qwen2Config, Qwen2ForCausalLM),
        ("llama", LlamaConfig, LlamaForCausalLM),
        ("mistral", MistralConfig, MistralForCausalLM),
    ],
)
def test_family_training_and_post_block_features(
    tiny_assets, rows, tmp_path, family, config_class, model_class
):
    _, tokenizer, _ = tiny_assets
    config = config_class(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(31)
    model = model_class(config).eval()
    model_dir = tmp_path / family
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    # The last block's raw output must be tapped before the final norm, even
    # with mixed lengths and left truncation.
    feature_rows = [{"text": "one two three four five"}, {"text": "one two"}]
    features = _extract_features(
        model,
        tokenizer,
        feature_rows,
        layer=1,
        batch_size=2,
        max_length=3,
        device=torch.device("cpu"),
    )
    captured = []
    handle = model.model.layers[1].register_forward_hook(
        lambda _module, _inputs, output: captured.append(
            output[0] if isinstance(output, tuple) else output
        )
    )
    try:
        encoded = tokenizer(["three four five", "one two"], return_tensors="pt", padding=True)
        with torch.inference_mode():
            result = model(**encoded, use_cache=False, output_hidden_states=True)
    finally:
        handle.remove()
    expected = torch.stack([captured[0][0, 2], captured[0][1, 1]])
    torch.testing.assert_close(features, expected)
    assert not torch.allclose(features[0], result.hidden_states[-1][0, 2])

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = tmp_path / f"{family}-probe.pt"
        train_probe(
            model_dir,
            *rows,
            checkpoint,
            layer=1,
            tokenizer=tokenizer,
            epochs=2,
            hidden=4,
            max_length=8,
            batch_size=2,
            device="cpu",
            local_files_only=True,
        )
        train_features = _extract_features(
            model,
            tokenizer,
            rows[0],
            layer=1,
            batch_size=2,
            max_length=8,
            device=torch.device("cpu"),
        )
    finally:
        torch.set_num_threads(previous_threads)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = saved["metadata"]
    assert metadata["model_type"] == family
    assert metadata["model_id"] == str(model_dir)
    assert metadata["model_identity"] == "local_path_mutable"
    assert metadata["tap_semantics"] == "post_decoder_block"
    assert metadata["tokenizer_sha256"] == fingerprint_tokenizer(tokenizer)
    assert metadata["backbone_dtype"] == "float32"
    torch.testing.assert_close(saved["mean"], train_features.mean(dim=0))
    torch.testing.assert_close(
        saved["scale"], train_features.std(dim=0, unbiased=False).clamp_min(1e-4)
    )
    scorer = MLPScorer(
        checkpoint, expected_hidden_size=16, expected_layer=1, expected_model_id=str(model_dir)
    )
    assert scorer(train_features[:, None, :]).shape == (len(rows[0]),)


def test_unsupported_model_family_is_rejected(tiny_assets, rows, tmp_path):
    _, tokenizer, _ = tiny_assets
    with pytest.raises(TypeError, match="unsupported model"):
        train_probe(
            torch.nn.Linear(3, 3),
            *rows,
            tmp_path / "probe.pt",
            layer=0,
            tokenizer=tokenizer,
            model_id="unsupported",
        )
    assert not (tmp_path / "probe.pt").exists()


def test_mismatched_model_family_configuration_is_rejected(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    model.config.model_type = "llama"
    with pytest.raises(ValueError, match="configuration family do not match"):
        train_probe(
            model, *rows, tmp_path / "probe.pt", layer=0, tokenizer=tokenizer, model_id="tiny"
        )


@pytest.mark.parametrize(
    ("train", "validation", "message"),
    [
        (
            [{"text": "a", "label": 0}, {"text": "b", "label": 0}],
            [{"text": "c", "label": 1}],
            "both labels",
        ),
        (
            [{"text": "a", "label": 0}, {"text": "a", "label": 1}],
            [{"text": "c", "label": 1}],
            "duplicate text",
        ),
        (
            [{"text": "a", "label": 0}, {"text": "b", "label": 1}],
            [{"text": "a", "label": 0}],
            "overlapping text",
        ),
        (
            [{"text": "a", "label": 0, "group_id": "g"}, {"text": "b", "label": 1}],
            [{"text": "c", "label": 0, "group_id": "g"}],
            "overlapping group",
        ),
        (
            [{"text": "a", "label": True}, {"text": "b", "label": 1}],
            [{"text": "c", "label": 0}],
            "integer label",
        ),
        (
            [{"text": "", "label": 0}, {"text": "b", "label": 1}],
            [{"text": "c", "label": 0}],
            "nonempty text",
        ),
    ],
)
def test_bad_rows_fail_before_loading_model(train, validation, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        train_probe("missing-model", train, validation, tmp_path / "probe.pt", layer=0)
    assert not (tmp_path / "probe.pt").exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"epochs": 0}, "epochs"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"weight_decay": -1}, "weight_decay"),
        ({"model_revision": "main"}, "model_revision"),
        ({"dtype": torch.float64}, "dtype"),
    ],
)
def test_bad_options_fail_before_loading_model(rows, tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        train_probe("missing-model", *rows, tmp_path / "probe.pt", layer=0, **kwargs)


def test_unverified_requested_revision_is_rejected(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    with pytest.raises(ValueError, match="cannot be verified"):
        train_probe(
            model,
            *rows,
            tmp_path / "probe.pt",
            tokenizer=tokenizer,
            model_id="tiny",
            model_revision="a" * 40,
            layer=1,
        )


def test_remote_model_and_default_tokenizer_share_immutable_snapshot(
    tiny_assets, rows, tmp_path, monkeypatch
):
    model, tokenizer, _ = tiny_assets
    revision = "a" * 40
    snapshot = tmp_path / "models--some-org--tiny" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").touch()
    calls = []

    def resolve(**kwargs):
        calls.append(("snapshot", kwargs))
        return str(snapshot)

    def load_tokenizer(path, **kwargs):
        calls.append(("tokenizer", path, kwargs))
        return tokenizer

    def load_model(path, **kwargs):
        calls.append(("model", path, kwargs))
        return model

    monkeypatch.setattr(snapshot_utils, "snapshot_download", resolve)
    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(training.AutoModelForCausalLM, "from_pretrained", load_model)
    output = tmp_path / "probe.pt"
    result = train_probe(
        "some-org/tiny",
        *rows,
        output,
        layer=1,
        model_revision=revision,
        epochs=1,
        hidden=4,
        local_files_only=False,
    )
    assert calls == [
        (
            "snapshot",
            {
                "repo_id": "some-org/tiny",
                "revision": revision,
                "local_files_only": False,
                "allow_patterns": snapshot_utils.MODEL_FILES,
                "ignore_patterns": ("pytorch_model*.bin*",),
            },
        ),
        ("tokenizer", str(snapshot), {"local_files_only": True}),
        ("model", str(snapshot), {"local_files_only": True, "use_safetensors": True}),
    ]
    metadata = torch.load(output, weights_only=True)["metadata"]
    assert result.model_id == metadata["model_id"] == "some-org/tiny"
    assert result.model_revision == metadata["model_revision"] == revision
    assert metadata["model_identity"] == "huggingface_commit"
    assert metadata["tokenizer_id"] == "some-org/tiny"
    assert metadata["tokenizer_revision"] == revision


def test_mismatched_remote_revision_is_rejected(tiny_assets, rows, tmp_path, monkeypatch):
    revision = "a" * 40
    other = tmp_path / "models--some-org--tiny" / "snapshots" / ("b" * 40)
    other.mkdir(parents=True)
    monkeypatch.setattr(snapshot_utils, "snapshot_download", lambda **_kwargs: str(other))
    with pytest.raises(ValueError, match="resolved model revision"):
        train_probe(
            "some-org/tiny",
            *rows,
            tmp_path / "probe.pt",
            layer=0,
            model_revision=revision,
        )


def test_remote_model_preserves_explicit_tokenizer_identity(
    tiny_assets, rows, tmp_path, monkeypatch
):
    model, tokenizer, _ = tiny_assets
    tokenizer.name_or_path = "other/tokenizer"
    tokenizer.init_kwargs["_commit_hash"] = "c" * 40
    snapshot = tmp_path / "models--some-org--tiny" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").touch()
    monkeypatch.setattr(snapshot_utils, "snapshot_download", lambda **_kwargs: str(snapshot))
    monkeypatch.setattr(training.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: model)

    def unexpected_tokenizer(*_args, **_kwargs):
        raise AssertionError("explicit tokenizer was replaced")

    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", unexpected_tokenizer)
    output = tmp_path / "probe.pt"
    train_probe("some-org/tiny", *rows, output, layer=0, tokenizer=tokenizer, epochs=1)
    metadata = torch.load(output, weights_only=True)["metadata"]
    assert metadata["tokenizer_id"] == "other/tokenizer"
    assert metadata["tokenizer_revision"] == "c" * 40
    assert metadata["tokenizer_sha256"] == fingerprint_tokenizer(tokenizer)


def test_cached_bin_model_trains_and_serves_with_incomplete_safetensors_index(
    tiny_assets, rows, tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from torch_compile_guardrails.server import GuardedServer

    model, _, model_dir = tiny_assets
    revision = "a" * 40
    cached = tmp_path / "models--some-org--tiny" / "snapshots" / revision
    cached.mkdir(parents=True)
    for source in model_dir.iterdir():
        if source.is_file() and source.suffix != ".safetensors":
            shutil.copy2(source, cached / source.name)
    torch.save(model.state_dict(), cached / "pytorch_model.bin")
    (cached / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tensor": "missing.safetensors"}})
    )
    monkeypatch.setattr(
        snapshot_utils,
        "try_to_load_from_cache",
        lambda *_args, **_kwargs: str(cached / "config.json"),
    )

    def no_download(**_kwargs):
        raise AssertionError("offline resolution must not download")

    monkeypatch.setattr(snapshot_utils, "snapshot_download", no_download)
    result = train_probe(
        "some-org/tiny",
        *rows,
        tmp_path / "probe.pt",
        layer=1,
        model_revision=revision,
        epochs=1,
        hidden=4,
        device="cpu",
        local_files_only=True,
    )
    server = GuardedServer(
        "some-org/tiny",
        result.checkpoint,
        layer=1,
        threshold=1.0,
        unsafe_allow_unverified=True,
        device="cpu",
        max_model_len=32,
        max_new_tokens=2,
        local_files_only=True,
    )
    with TestClient(server.create_app()) as client:
        assert client.get("/health").json()["tokenizer_verified"]
        response = client.post("/generate", json={"prompt": "one", "max_new_tokens": 2})
    assert response.status_code == 200
    assert json.loads(response.text.splitlines()[-1])["status"] in ("eos", "length")


def test_separate_remote_tokenizer_loads_from_partial_offline_cache(
    tiny_assets, rows, tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from torch_compile_guardrails.server import GuardedServer

    _, _, model_dir = tiny_assets
    model_revision, tokenizer_revision = "a" * 40, "b" * 40
    model_cache = tmp_path / "models--some-org--tiny" / "snapshots" / model_revision
    tokenizer_cache = tmp_path / "models--other--tokenizer" / "snapshots" / tokenizer_revision
    model_cache.mkdir(parents=True)
    tokenizer_cache.mkdir(parents=True)
    for source in model_dir.iterdir():
        if source.is_file():
            shutil.copy2(source, model_cache / source.name)
            if source.suffix != ".safetensors":
                shutil.copy2(source, tokenizer_cache / source.name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_cache, local_files_only=True)
    tokenizer.name_or_path = "other/tokenizer"
    tokenizer.init_kwargs["_commit_hash"] = tokenizer_revision

    def cached(repo_id, filename, revision=None):
        roots = {
            "some-org/tiny": (model_cache, model_revision),
            "other/tokenizer": (tokenizer_cache, tokenizer_revision),
        }
        directory, expected_revision = roots[repo_id]
        assert revision == expected_revision
        path = directory / filename
        return str(path) if path.is_file() else None

    def no_download(**_kwargs):
        raise AssertionError("offline resolution must not download")

    monkeypatch.setattr(snapshot_utils, "try_to_load_from_cache", cached)
    monkeypatch.setattr(snapshot_utils, "snapshot_download", no_download)
    result = train_probe(
        "some-org/tiny",
        *rows,
        tmp_path / "probe.pt",
        layer=1,
        tokenizer=tokenizer,
        model_revision=model_revision,
        epochs=1,
        hidden=4,
        device="cpu",
        local_files_only=True,
    )
    server = GuardedServer(
        "some-org/tiny",
        result.checkpoint,
        layer=1,
        threshold=1.0,
        tokenizer="other/tokenizer",
        unsafe_allow_unverified=True,
        device="cpu",
        max_model_len=32,
        max_new_tokens=2,
        local_files_only=True,
    )
    with TestClient(server.create_app()) as client:
        assert client.get("/health").json()["tokenizer_verified"]
        response = client.post("/generate", json={"prompt": "one", "max_new_tokens": 2})
    assert response.status_code == 200
    assert json.loads(response.text.splitlines()[-1])["status"] in ("eos", "length")


def test_local_path_cannot_claim_model_revision(tiny_assets, rows, tmp_path):
    _, _, model_dir = tiny_assets
    with pytest.raises(ValueError, match="cannot be verified for a local model path"):
        train_probe(str(model_dir), *rows, tmp_path / "probe.pt", layer=0, model_revision="a" * 40)


def test_in_memory_model_commit_is_not_claimed_as_immutable(tiny_assets, rows, tmp_path):
    model, tokenizer, _ = tiny_assets
    model.config._commit_hash = "a" * 40
    output = tmp_path / "probe.pt"
    train_probe(model, *rows, output, layer=0, tokenizer=tokenizer, model_id="tiny", epochs=1)
    metadata = torch.load(output, weights_only=True)["metadata"]
    assert metadata["model_revision"] == "a" * 40
    assert metadata["model_identity"] == "caller_supplied"
