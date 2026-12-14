import asyncio
import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest


def load_test_server(monkeypatch):
    pytest.importorskip("fastapi")
    modules = {
        "vllm": {"SamplingParams": object},
        "vllm.engine": {},
        "vllm.engine.arg_utils": {"AsyncEngineArgs": object},
        "vllm.sampling_params": {"RequestOutputKind": object},
        "vllm.v1": {},
        "vllm.v1.engine": {},
        "vllm.v1.engine.async_llm": {"AsyncLLM": object},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    path = (
        Path(__file__).resolve().parents[1]
        / "src/torch_compile_guardrails/integrations/vllm/server.py"
    )
    spec = importlib.util.spec_from_file_location("guardrails_test_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_http_rejects_policy_overrides_before_engine(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    module = load_test_server(monkeypatch)
    args = Namespace(
        mode="strict",
        policy_threshold=0.75,
        allow_all_override=False,
        enable_test_controls=False,
        max_model_len=100,
    )
    app = module.make_app(args)
    app.state.tokenizer = range(32)
    app.state.engine = object()
    client = TestClient(app)
    assert client.post("/generate", json=[]).status_code == 400
    assert (
        client.post(
            "/generate", content=b"{", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/generate", content=b"\xff", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )
    base = {"prompt_token_ids": [1, 2], "max_tokens": 2}
    for change in (
        {"all_allow": True},
        {"threshold": 1.0},
        {"audit": True},
        {"force_token_id": 1},
        {"inject": {"block_at": 0}},
        {"prompt_token_ids": [32]},
        {"natural_eos": "false"},
        {"temperature": -1},
    ):
        response = client.post("/generate", json=base | change)
        assert response.status_code == 400


def test_periodic_engine_stats_are_emitted_and_cancelled(monkeypatch):
    module = load_test_server(monkeypatch)

    async def run():
        ready = asyncio.Event()

        class Engine:
            count = 0

            async def do_log_stats(self):
                self.count += 1
                if self.count >= 2:
                    ready.set()

        engine = Engine()
        task = asyncio.create_task(module.log_engine_stats(engine, 0.001))
        await asyncio.wait_for(ready.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine.count >= 2

    asyncio.run(run())


def test_server_lifespan_starts_stats_and_shuts_down(monkeypatch):
    module = load_test_server(monkeypatch)
    monkeypatch.setattr(
        sys.modules["vllm"],
        "envs",
        types.SimpleNamespace(VLLM_LOG_STATS_INTERVAL=0.001),
        raising=False,
    )
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(module, "AsyncEngineArgs", lambda **kwargs: kwargs)

    class Engine:
        count = 0
        stopped = False

        async def do_log_stats(self):
            self.count += 1

        def shutdown(self):
            self.stopped = True

    engine = Engine()
    monkeypatch.setattr(
        module, "AsyncLLM", types.SimpleNamespace(from_engine_args=lambda *a: engine)
    )
    args = Namespace(
        mode="immediate",
        model="model",
        compilation_mode=None,
        cudagraph_mode=None,
        profile_dir=None,
        max_model_len=100,
        max_num_seqs=2,
        max_num_batched_tokens=100,
        gpu_memory_utilization=0.8,
        num_gpu_blocks_override=None,
        cudagraph_metrics=False,
        prefix_caching=False,
        chunked_prefill=True,
        enforce_eager=False,
        engine_stats=True,
    )
    app = module.make_app(args)

    async def run():
        async with app.router.lifespan_context(app):
            for _ in range(100):
                if engine.count >= 2:
                    break
                await asyncio.sleep(0.001)
            assert engine.count >= 2
        assert engine.stopped

    asyncio.run(run())
