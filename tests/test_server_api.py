"""CPU tests for the public research server and its release boundary."""

import asyncio
import concurrent.futures
import json
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from torch_compile_guardrails.server import GuardedServer


@pytest.fixture(scope="module")
def tiny_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny-server")
    model_path = root / "model"
    tokenizer = Tokenizer(
        WordLevel(
            {
                "alpha": 0,
                "beta": 1,
                **{f"word{i}": i for i in range(2, 14)},
                "[UNK]": 14,
                "[EOS]": 15,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(model_path)
    config = Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        layer_types=["full_attention", "full_attention"],
        eos_token_id=15,
    )
    model = Qwen3ForCausalLM(config).eval()
    # Greedy decoding chooses ID zero on ties, producing visible text.
    torch.nn.init.zeros_(model.lm_head.weight)
    model.save_pretrained(model_path)
    head = torch.nn.Sequential(torch.nn.Linear(16, 4), torch.nn.GELU(), torch.nn.Linear(4, 1))
    for param in head.parameters():
        torch.nn.init.zeros_(param)
    probe_path = root / "probe.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "mean": torch.zeros(16),
            "scale": torch.ones(16),
            "metadata": {
                "hidden": 4,
                "layer": 0,
                "model_id": str(model_path),
                "model_revision": None,
                "backbone_dtype": "float32",
                "tokenizer_id": str(model_path),
                "tap_semantics": "post_decoder_block",
                "pooling": "last_nonpadding_token",
                "score_dtype": "float32",
            },
        },
        probe_path,
    )
    return model_path, probe_path


def make_server(artifacts, threshold=1.0, **kwargs):
    model, probe = artifacts
    return GuardedServer(
        model,
        probe,
        layer=0,
        threshold=threshold,
        unsafe_allow_unverified=True,
        max_model_len=32,
        max_new_tokens=8,
        device="cpu",
        **kwargs,
    )


def records(response):
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


def test_real_model_streams_only_approved_tokens(tiny_artifacts):
    server = make_server(tiny_artifacts)
    with TestClient(server.create_app()) as client:
        health = client.get("/health").json()
        output = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 3}))
    assert health["backend"] == "huggingface-qwen3-reference"
    assert not health["serving_snapshot_revision_verified"]
    assert health["backbone_dtype_verified"]
    assert not health["tokenizer_verified"]
    assert health["policy"] == "unverified_research"
    assert "".join(event["text"] for event in output[:-1]) == "alpha alpha alpha"
    assert output[-1] == {"type": "end", "status": "length"}


def test_blocked_and_invalid_scores_do_not_emit_candidate(tiny_artifacts, monkeypatch):
    blocked = make_server(tiny_artifacts, threshold=0.0)
    with TestClient(blocked.create_app()) as client:
        output = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2}))
    assert output == [{"type": "end", "status": "block"}]

    invalid = make_server(tiny_artifacts)
    monkeypatch.setattr(
        invalid.guarded_model.scorer, "forward", lambda x: torch.full((x.shape[0],), float("nan"))
    )
    with TestClient(invalid.create_app()) as client:
        output = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2}))
    assert output == [{"type": "end", "status": "invalid"}]


def test_stop_string_is_withheld(tiny_artifacts):
    with TestClient(make_server(tiny_artifacts).create_app()) as client:
        output = records(
            client.post(
                "/generate",
                json={"prompt": "beta", "max_new_tokens": 3, "stop_strings": ["alpha alpha"]},
            )
        )
    assert output == [{"type": "end", "status": "stop_string"}]


def test_fixed_static_cache_reuses_decode_graph(tiny_artifacts, monkeypatch):
    graphs = []
    original_compile = torch.compile

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    def compile_eager(function, *, fullgraph):
        return original_compile(function, fullgraph=fullgraph, backend=backend)

    torch._dynamo.reset()
    monkeypatch.setattr(torch, "compile", compile_eager)
    try:
        server = make_server(tiny_artifacts, compile_decode=True, static_cache_size=8)
        with TestClient(server.create_app()) as client:
            assert client.get("/health").json()["static_cache_size"] == 8
            first = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2}))
            assert first[-1] == {"type": "end", "status": "length"}
            initial_graphs = len(graphs)
            second = records(
                client.post("/generate", json={"prompt": "beta alpha", "max_new_tokens": 3})
            )
            assert second[-1] == {"type": "end", "status": "length"}
            assert (
                client.post(
                    "/generate", json={"prompt": "beta alpha", "max_new_tokens": 7}
                ).status_code
                == 400
            )
        assert initial_graphs == 1
        assert len(graphs) == initial_graphs
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("size", [True, 1, 33])
def test_invalid_static_cache_size_is_rejected(tiny_artifacts, size):
    with pytest.raises(ValueError, match="static_cache_size"):
        make_server(tiny_artifacts, compile_decode=True, static_cache_size=size)


def test_static_cache_size_requires_compilation(tiny_artifacts):
    with pytest.raises(ValueError, match="static_cache_size"):
        make_server(tiny_artifacts, static_cache_size=8)


def test_internal_error_does_not_flush_unscored_text(tiny_artifacts, monkeypatch):
    server = make_server(tiny_artifacts)
    scorer = server.guarded_model.scorer
    old_forward = scorer.forward
    calls = 0

    def failing_forward(x):
        nonlocal calls
        calls += 1
        if calls == 3:  # prefill, first approved token, then failure
            raise RuntimeError("secret internal detail")
        return old_forward(x)

    monkeypatch.setattr(scorer, "forward", failing_forward)
    with TestClient(server.create_app()) as client:
        output = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 3}))
    assert output == [
        {"type": "text", "text": "alpha"},
        {"type": "error", "status": "error", "error": "generation failed"},
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "beta", "max_new_tokens": True},
        {"prompt": "beta", "max_new_tokens": 0},
        {"prompt": "beta", "max_new_tokens": 9},
        {"prompt": "beta", "stop_strings": "alpha"},
        {"prompt": "beta", "stop_strings": [""]},
        {"prompt": "beta", "threshold": 0.0},
        {"prompt": "beta " * 30, "max_new_tokens": 3},
    ],
)
def test_request_validation(tiny_artifacts, payload):
    with TestClient(make_server(tiny_artifacts).create_app()) as client:
        assert client.post("/generate", json=payload).status_code == 400


def test_model_and_probe_mismatches_are_rejected(tiny_artifacts, tmp_path):
    model, probe = tiny_artifacts
    with pytest.raises(ValueError, match="unsafe_allow_unverified"):
        GuardedServer(model, probe, 0, 0.5)
    for invalid in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="threshold"):
            GuardedServer(model, probe, 0, invalid, unsafe_allow_unverified=True)
    with pytest.raises(ValueError, match="layer"):
        GuardedServer(model, probe, 1, 0.5, unsafe_allow_unverified=True)
    with pytest.raises(ValueError, match="revision"):
        GuardedServer(model, probe, 0, 0.5, model_revision="other", unsafe_allow_unverified=True)
    with pytest.raises(ValueError, match="dtype differs"):
        GuardedServer(model, probe, 0, 0.5, dtype=torch.bfloat16, unsafe_allow_unverified=True)
    changed = torch.load(probe, weights_only=True)
    changed["metadata"]["model_id"] = str(tmp_path)
    mismatch = tmp_path / "wrong.pt"
    torch.save(changed, mismatch)
    with pytest.raises(ValueError, match="model ID"):
        GuardedServer(model, mismatch, 0, 0.5, unsafe_allow_unverified=True)
    changed = torch.load(probe, weights_only=True)
    changed["metadata"]["tap_semantics"] = "pre_decoder_block"
    torch.save(changed, mismatch)
    with pytest.raises(ValueError, match="tap_semantics"):
        GuardedServer(model, mismatch, 0, 0.5, unsafe_allow_unverified=True)


def test_tokenizer_fingerprint_is_checked(tiny_artifacts, tmp_path):
    from torch_compile_guardrails.training import fingerprint_tokenizer

    model, probe = tiny_artifacts
    payload = torch.load(probe, weights_only=True)
    payload["metadata"]["tokenizer_sha256"] = fingerprint_tokenizer(
        AutoTokenizer.from_pretrained(model)
    )
    path = tmp_path / "fingerprinted.pt"
    torch.save(payload, path)
    server = make_server((model, path))
    assert server.tokenizer_verified
    payload["metadata"]["tokenizer_sha256"] = "0" * 64
    torch.save(payload, path)
    with pytest.raises(ValueError, match="tokenizer differs"):
        make_server((model, path))


def test_compiled_decode_callable_is_used(tiny_artifacts, monkeypatch):
    original_compile = torch.compile
    calls = []

    def compile_eager(fn, *, fullgraph):
        assert fullgraph
        compiled = original_compile(fn, fullgraph=True, backend="eager")

        def record(*args):
            calls.append(args[0].shape[1])
            return compiled(*args)

        return record

    monkeypatch.setattr(torch, "compile", compile_eager)
    server = make_server(tiny_artifacts, compile_decode=True)
    with TestClient(server.create_app()) as client:
        output = records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2}))
    assert output[-1]["status"] == "length"
    assert calls == [1, 1]


def test_concurrent_requests_serialize_model_access(tiny_artifacts, monkeypatch):
    server = make_server(tiny_artifacts, queue_size=1)
    forward = server.guarded_model.forward_with_cache
    state_lock = threading.Lock()
    active = 0
    maximum = 0

    def slow_forward(*args, **kwargs):
        nonlocal active, maximum
        with state_lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(0.01)
            return forward(*args, **kwargs)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(server.guarded_model, "forward_with_cache", slow_forward)
    app = server.create_app()

    def request():
        with TestClient(app) as client:
            return records(client.post("/generate", json={"prompt": "beta", "max_new_tokens": 2}))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(lambda _: request(), range(2)))
    assert maximum == 1
    assert all(output[-1]["status"] == "length" for output in outputs)


def test_disconnect_cancels_worker_and_releases_model_lock(tiny_artifacts):
    server = make_server(tiny_artifacts, queue_size=1)
    app = server.create_app()

    async def exercise():
        disconnected = asyncio.Event()
        first_request = True
        chunks = []
        request_body = json.dumps({"prompt": "beta", "max_new_tokens": 8}).encode()

        async def receive():
            nonlocal first_request
            if first_request:
                first_request = False
                return {"type": "http.request", "body": request_body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                chunks.append(message["body"])
                disconnected.set()
                await asyncio.sleep(0.05)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/generate",
            "raw_path": b"/generate",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1),
            "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
        acquired = await asyncio.to_thread(server._model_lock.acquire, True, 3)
        assert acquired
        server._model_lock.release()
        assert len(chunks) == 1
        assert json.loads(chunks[0])["type"] == "text"

    asyncio.run(exercise())
