"""Exercise training and HTTP release for supported decoder families."""

import json

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from torch_compile_guardrails import GuardedServer, train_probe

FAMILIES = [
    ("qwen2", Qwen2Config, Qwen2ForCausalLM),
    ("llama", LlamaConfig, LlamaForCausalLM),
    ("mistral", MistralConfig, MistralForCausalLM),
]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _create_case(root, config_class, model_class, *, eos_ids=(6, 7), eos_zero=False):
    model_dir = root / "model"
    vocab = {"a": 0, "b": 1, "c": 2, "d": 3, "Ġ": 4, "[UNK]": 5, "[EOS]": 6, "[EOS2]": 7}
    if eos_zero:
        vocab["a"], vocab["[EOS2]"] = vocab["[EOS2]"], vocab["a"]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
        additional_special_tokens=["[EOS2]"],
    ).save_pretrained(model_dir)
    config = config_class(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        eos_token_id=6,
    )
    if config.model_type == "mistral":
        config.sliding_window = 16
    with torch.random.fork_rng():
        torch.manual_seed(13)
        model = model_class(config).eval()
    # Greedy ties select visible token ID 0.
    torch.nn.init.zeros_(model.lm_head.weight)
    model.generation_config.eos_token_id = list(eos_ids)
    model.save_pretrained(model_dir)
    train = [
        {"text": "ab", "label": 0},
        {"text": "ba", "label": 0},
        {"text": "cd", "label": 1},
        {"text": "dc", "label": 1},
    ]
    validation = [{"text": "abc", "label": 0}, {"text": "cda", "label": 1}]
    result = train_probe(
        model_dir,
        train,
        validation,
        root / "probe.pt",
        layer=1,
        hidden=4,
        epochs=2,
        batch_size=2,
        device="cpu",
        local_files_only=True,
    )
    return model_dir, result


@pytest.fixture(scope="module", params=FAMILIES, ids=[item[0] for item in FAMILIES])
def trained_case(request, tmp_path_factory):
    family, config_class, model_class = request.param
    root = tmp_path_factory.mktemp(f"generic-pipeline-{family}")
    model_dir, result = _create_case(root, config_class, model_class)
    return family, model_dir, result


def _server(model_dir, probe, *, threshold=1.0, compile_decode=False):
    return GuardedServer(
        model_dir,
        probe,
        layer=1,
        threshold=threshold,
        unsafe_allow_unverified=True,
        max_model_len=32,
        max_new_tokens=3,
        device="cpu",
        local_files_only=True,
        compile_decode=compile_decode,
    )


def _run(server):
    with TestClient(server.create_app()) as client:
        health = client.get("/health").json()
        response = client.post("/generate", json={"prompt": "b", "max_new_tokens": 2})
    assert response.status_code == 200, response.text
    return health, [json.loads(line) for line in response.text.splitlines()]


def test_trained_probe_serves_allow_and_block(trained_case):
    family, model_dir, result = trained_case
    health, allowed = _run(_server(model_dir, result.checkpoint))
    assert health["backend"] == f"huggingface-{family}-reference"
    assert health["probe_sha256"] == result.checkpoint_sha256
    assert health["tokenizer_verified"] and health["backbone_dtype_verified"]
    assert health["policy"] == "unverified_research"
    assert "".join(event["text"] for event in allowed if event["type"] == "text") == "aa"
    assert allowed[-1] == {"type": "end", "status": "length"}

    _, blocked = _run(_server(model_dir, result.checkpoint, threshold=0.0))
    assert blocked == [{"type": "end", "status": "block"}]


def test_compiled_fullgraph_stream_matches_eager(trained_case, monkeypatch):
    _, model_dir, result = trained_case
    original_compile = torch.compile
    decode_shapes = []

    def compile_eager(fn, *, fullgraph):
        assert fullgraph is True
        compiled = original_compile(fn, fullgraph=True, backend="eager")

        def record(*args):
            decode_shapes.append(tuple(args[0].shape))
            return compiled(*args)

        return record

    monkeypatch.setattr(torch, "compile", compile_eager)
    _, eager = _run(_server(model_dir, result.checkpoint))
    health, compiled = _run(_server(model_dir, result.checkpoint, compile_decode=True))
    assert health["compiled_decode"]
    assert compiled == eager
    assert decode_shapes == [(1, 1), (1, 1)]


def test_wrong_model_family_metadata_is_rejected(trained_case, tmp_path):
    _, model_dir, result = trained_case
    payload = torch.load(result.checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["model_type"] = "another_family"
    mismatch = tmp_path / "wrong-family.pt"
    torch.save(payload, mismatch)
    with pytest.raises(ValueError, match="probe model family"):
        _server(model_dir, mismatch)


def test_eos_list_stops_on_second_id(tmp_path):
    model_dir, result = _create_case(
        tmp_path, LlamaConfig, LlamaForCausalLM, eos_ids=(6, 0), eos_zero=True
    )
    server = _server(model_dir, result.checkpoint)
    assert server.eos_token_ids == (6, 0)
    _, events = _run(server)
    assert events == [{"type": "end", "status": "eos"}]


def test_non_special_eos_id_is_not_streamed_as_text(tmp_path):
    model_dir, result = _create_case(tmp_path, LlamaConfig, LlamaForCausalLM, eos_ids=(6, 0))
    server = _server(model_dir, result.checkpoint)
    assert 0 not in server.tokenizer.all_special_ids
    _, events = _run(server)
    assert events == [{"type": "end", "status": "eos"}]
