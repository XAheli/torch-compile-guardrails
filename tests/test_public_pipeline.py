"""Exercise the public training and HTTP serving APIs together on CPU."""

import json

import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from torch_compile_guardrails import GuardedServer, supported_model_families, train_probe


def test_public_model_families():
    assert supported_model_families() == ("llama", "mistral", "qwen2", "qwen3")


def test_train_checkpoint_then_serve_allow_and_block(tmp_path):
    model_path = tmp_path / "model"
    backend = Tokenizer(
        WordLevel(
            {
                "alpha": 0,
                "beta": 1,
                "gamma": 2,
                "delta": 3,
                "epsilon": 4,
                "zeta": 5,
                "[UNK]": 6,
                "[EOS]": 7,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(model_path)
    config = Qwen3Config(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=["full_attention", "full_attention"],
        eos_token_id=7,
    )
    with torch.random.fork_rng():
        torch.manual_seed(13)
        model = Qwen3ForCausalLM(config).eval()
    # Greedy ties select the visible, non-EOS token "alpha".
    torch.nn.init.zeros_(model.lm_head.weight)
    model.save_pretrained(model_path)

    train = [
        {"text": "alpha beta", "label": 0},
        {"text": "beta gamma", "label": 0},
        {"text": "gamma delta", "label": 1},
        {"text": "delta epsilon", "label": 1},
    ]
    validation = [
        {"text": "epsilon zeta", "label": 0},
        {"text": "zeta beta", "label": 1},
    ]
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = train_probe(
            model_path,
            train,
            validation,
            tmp_path / "probe.pt",
            layer=1,
            hidden=4,
            epochs=2,
            batch_size=2,
            device="cpu",
            local_files_only=True,
        )

        def run(threshold):
            server = GuardedServer(
                model_path,
                result.checkpoint,
                layer=1,
                threshold=threshold,
                unsafe_allow_unverified=True,
                max_model_len=32,
                max_new_tokens=3,
                device="cpu",
                local_files_only=True,
            )
            with TestClient(server.create_app()) as client:
                health = client.get("/health").json()
                response = client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2})
            assert response.status_code == 200
            return health, [json.loads(line) for line in response.text.splitlines()]

        health, allowed = run(1.0)
        assert health["probe_sha256"] == result.checkpoint_sha256
        assert health["tokenizer_verified"] and health["backbone_dtype_verified"]
        assert health["policy"] == "unverified_research"
        assert "".join(event["text"] for event in allowed if event["type"] == "text") == (
            "alpha alpha"
        )
        assert allowed[-1] == {"type": "end", "status": "length"}

        _, blocked = run(0.0)
        assert blocked == [{"type": "end", "status": "block"}]
    finally:
        torch.set_num_threads(original_threads)
