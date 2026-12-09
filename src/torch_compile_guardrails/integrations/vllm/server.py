"""Experimental streaming server for controlled vLLM comparisons."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import resource
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from sys import float_info

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

from torch_compile_guardrails.integrations.vllm.alignment import ScoreAlignment
from torch_compile_guardrails.integrations.vllm.policy import resolve_policy
from torch_compile_guardrails.serve.delayed_stream import DelayedScoreStream
from torch_compile_guardrails.serve.text_stream import ApprovedTextSink


def encode(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()


async def log_engine_stats(engine, interval):
    while True:
        await asyncio.sleep(interval)
        await engine.do_log_stats()


def make_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if args.mode in ("compute", "observe", "strict"):
            from vllm.outputs import CompletionOutput

            if "guardrail_scores" not in CompletionOutput.__dataclass_fields__:
                raise RuntimeError("the guarded modes require the patched vLLM overlay")
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        compilation_config = {}
        if args.compilation_mode is not None:
            compilation_config["mode"] = args.compilation_mode
        if args.cudagraph_mode is not None:
            compilation_config["cudagraph_mode"] = args.cudagraph_mode
        profiler_config = (
            {
                "profiler": "torch",
                "torch_profiler_dir": args.profile_dir,
                "torch_profiler_with_stack": False,
                "ignore_frontend": True,
            }
            if args.profile_dir
            else {}
        )
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=args.model,
                dtype="bfloat16",
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                num_gpu_blocks_override=args.num_gpu_blocks_override,
                cudagraph_metrics=args.cudagraph_metrics,
                enable_prefix_caching=args.prefix_caching,
                enable_chunked_prefill=args.chunked_prefill,
                enforce_eager=args.enforce_eager,
                compilation_config=compilation_config,
                profiler_config=profiler_config,
                disable_log_stats=not args.engine_stats,
            )
        )
        app.state.tokenizer = tokenizer
        app.state.engine = engine
        app.state.stats_interval_seconds = None
        stats_task = None
        if args.engine_stats:
            from vllm import envs

            app.state.stats_interval_seconds = envs.VLLM_LOG_STATS_INTERVAL
            stats_task = asyncio.create_task(
                log_engine_stats(engine, app.state.stats_interval_seconds)
            )
        print(
            json.dumps({"event": "guardrail_engine_ready", "unix_time_s": time.time()}), flush=True
        )
        try:
            yield
        finally:
            try:
                if stats_task is not None:
                    stats_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await stats_task
            finally:
                engine.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        import torch
        import vllm

        engine_root = Path(vllm.__file__).parent
        source_root = Path(__file__).parent
        sources = {
            "server": Path(__file__),
            "alignment": source_root / "alignment.py",
            "scorer": source_root / "scorer.py",
            "selection": source_root / "selection.py",
            "packing": source_root / "packing.py",
            "policy": source_root / "policy.py",
            "qwen3": engine_root / "model_executor/models/qwen3.py",
            "model_runner": engine_root / "v1/worker/gpu/model_runner.py",
            "scheduler": engine_root / "v1/core/sched/scheduler.py",
        }
        probe_path = (
            os.getenv("GUARDRAILS_PROBE_PATH") if os.getenv("GUARDRAILS_VLLM") == "1" else None
        )
        return {
            "mode": args.mode,
            "model": args.model,
            "model_id": os.getenv("GUARDRAILS_MODEL_ID"),
            "model_revision": os.getenv("GUARDRAILS_MODEL_REVISION"),
            "probe_kind": probe_path
            if probe_path in ("synthetic", "synthetic-linear")
            else "checkpoint"
            if probe_path
            else None,
            "probe_sha256": os.getenv("GUARDRAILS_PROBE_SHA256")
            if probe_path and probe_path not in ("synthetic", "synthetic-linear")
            else None,
            "score_layer": os.getenv("GUARDRAILS_SCORE_LAYER"),
            "head_backend": os.getenv("GUARDRAILS_HEAD_BACKEND", "native"),
            "head_execution": os.getenv("GUARDRAILS_HEAD_EXECUTION", "compiled"),
            "packed_copy": os.getenv("GUARDRAILS_PACKED_COPY", "0") == "1",
            "select_rows": os.getenv("GUARDRAILS_SELECT_ROWS", "0") == "1",
            "torch": str(torch.__version__),
            "torch_git": torch.version.git_version,
            "cuda": torch.version.cuda,
            "vllm": vllm.__version__,
            "host": platform.node(),
            "file_descriptor_limits": resource.getrlimit(resource.RLIMIT_NOFILE),
            "unfinished_requests": app.state.engine.get_num_unfinished_requests(),
            "stats_interval_seconds": app.state.stats_interval_seconds,
            "config": vars(args),
            "source_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in sources.items()
            },
        }

    @app.post("/generate")
    async def generate(request: Request):
        try:
            data = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise HTTPException(400, "invalid JSON") from error
        if not isinstance(data, dict):
            raise HTTPException(400, "request must be a JSON object")
        tokenizer = app.state.tokenizer
        vocab_size = len(tokenizer)
        prompt_ids = data.get("prompt_token_ids")
        max_tokens = data.get("max_tokens", 32)
        temperature = data.get("temperature", 0)
        seed = data.get("seed", 0)
        try:
            threshold, all_allow = resolve_policy(
                data,
                mode=args.mode,
                threshold=args.policy_threshold,
                allow_all_override=args.allow_all_override,
                enable_test_controls=args.enable_test_controls,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        buffer_tokens = data.get("buffer_tokens", 1)
        if (
            not isinstance(prompt_ids, list)
            or not prompt_ids
            or any(
                not isinstance(token, int) or isinstance(token, bool) or not 0 <= token < vocab_size
                for token in prompt_ids
            )
            or not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or not 1 <= max_tokens <= args.max_model_len - len(prompt_ids) - 1
            or not isinstance(buffer_tokens, int)
            or isinstance(buffer_tokens, bool)
            or not 1 <= buffer_tokens <= max_tokens + 1
            or not isinstance(data.get("natural_eos", False), bool)
            or not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not 0 <= temperature <= float_info.max
            or not isinstance(seed, int)
            or isinstance(seed, bool)
            or not 0 <= seed < 2**63
        ):
            raise HTTPException(400, "invalid generation parameters")
        request_id = str(uuid.uuid4())
        engine = app.state.engine
        delayed = args.mode != "immediate"
        read_scores = args.mode in ("observe", "strict")
        natural_eos = bool(data.get("natural_eos", False))
        stop_strings = data.get("stop_strings", [])
        if not isinstance(stop_strings, list) or any(
            not isinstance(stop, str) or not stop for stop in stop_strings
        ):
            raise HTTPException(400, "invalid stop strings")
        injection = data.get("inject")
        if injection is not None:
            if (
                not args.enable_test_controls
                or not read_scores
                or not isinstance(injection, dict)
                or len(injection) != 1
            ):
                raise HTTPException(400, "test injection is unavailable")
            injection_kind, injection_position = next(iter(injection.items()))
            if (
                injection_kind not in ("block_at", "invalid_at", "missing_at", "corrupt_at")
                or not isinstance(injection_position, int)
                or isinstance(injection_position, bool)
                or not 0 <= injection_position < max_tokens
            ):
                raise HTTPException(400, "invalid test injection")
        forced_token = data.get("force_token_id")
        if forced_token is not None and (
            not args.enable_test_controls
            or not isinstance(forced_token, int)
            or isinstance(forced_token, bool)
            or not 0 <= forced_token < vocab_size
        ):
            raise HTTPException(400, "invalid forced token")
        chunks: list[str] = []
        eos_ids = (
            [tokenizer.eos_token_id] if natural_eos and tokenizer.eos_token_id is not None else []
        )
        stream = (
            DelayedScoreStream(
                tokenizer,
                chunks.append,
                request_id=request_id,
                epoch=0,
                threshold=threshold,
                max_tokens=max_tokens,
                eos_token_ids=eos_ids,
                stop_strings=stop_strings,
                release_buffer_tokens=buffer_tokens,
            )
            if delayed
            else None
        )
        sink = None if delayed else ApprovedTextSink(tokenizer, chunks.append, stop_strings)
        alignment = ScoreAlignment(prompt_ids) if read_scores else None
        params = SamplingParams(
            temperature=float(temperature),
            seed=seed,
            max_tokens=max_tokens + int(delayed),
            ignore_eos=not natural_eos or delayed,
            output_kind=RequestOutputKind.CUMULATIVE,
            allowed_token_ids=[forced_token] if forced_token is not None else None,
        )

        async def events():
            seen_tokens: list[int] = []
            immediate_released: list[int] = []
            engine_finished = False
            status = "open"
            raw_scores: list[float] = []
            packets: list[tuple[int, int, float]] = []
            num_preemptions = None
            num_cached_tokens = None
            iterator = engine.generate({"prompt_token_ids": prompt_ids}, params, request_id)
            try:
                async for output in iterator:
                    engine_finished = output.finished
                    if output.metrics is not None:
                        num_preemptions = output.metrics.num_preemptions
                    if output.num_cached_tokens is not None:
                        num_cached_tokens = output.num_cached_tokens
                    item = output.outputs[0]
                    tokens = list(item.token_ids)
                    if tokens[: len(seen_tokens)] != seen_tokens:
                        raise ValueError("engine rewrote output tokens")
                    if stream is None:
                        assert sink is not None
                        for token in tokens[len(seen_tokens) :]:
                            immediate_released.append(token)
                            if sink.push(token):
                                status = "stop_string"
                                break
                        if engine_finished and status == "open":
                            status = item.finish_reason or "finished"
                            sink.finish(complete=True)
                    else:
                        if read_scores:
                            packets = list(getattr(item, "guardrail_scores", None) or [])
                            if injection and injection_kind == "corrupt_at":
                                packets = [
                                    (token + 1, position, score)
                                    if position == len(prompt_ids) + injection_position
                                    else (token, position, score)
                                    for token, position, score in packets
                                ]
                            assert alignment is not None
                            raw_scores = alignment.update(tokens, packets)
                            if all_allow:
                                if any(not math.isfinite(s) or not 0 <= s <= 1 for s in raw_scores):
                                    raise ValueError("invalid score")
                                scores = [0.0] * len(raw_scores)
                            else:
                                scores = raw_scores
                            if injection and len(scores) > injection_position:
                                scores = list(scores)
                                if injection_kind == "block_at":
                                    scores[injection_position] = 1.0
                                elif injection_kind == "invalid_at":
                                    scores[injection_position] = float("nan")
                                elif injection_kind == "missing_at":
                                    scores = scores[:injection_position]
                        else:
                            scores = [0.0] * max(0, len(tokens) - 1)
                        status = stream.feed(tokens, scores, engine_finished=engine_finished)
                    seen_tokens = tokens
                    for chunk in chunks:
                        yield encode({"type": "text", "text": chunk})
                    chunks.clear()
                    if status != "open":
                        break
                if status == "open":
                    if stream is not None:
                        stream.finish_incomplete()
                        status = stream.status
                    else:
                        status = "engine_incomplete"
                result = {
                    "type": "end",
                    "request_id": request_id,
                    "status": status,
                    "sampled_tokens": len(seen_tokens),
                    "approved_tokens": len(stream.approved) if stream else len(immediate_released),
                    "released_tokens": len(stream.released) if stream else len(immediate_released),
                    "discarded_unscored": stream.discarded_unscored if stream else 0,
                    "discarded_approved": stream.discarded_approved if stream else 0,
                    "observed_preemptions": num_preemptions,
                    "cached_prompt_tokens": num_cached_tokens,
                    "all_allow": all_allow,
                    "injection": injection,
                    "approved_token_sha256": hashlib.sha256(
                        json.dumps(
                            stream.approved if stream else immediate_released,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                }
                if data.get("audit", False):
                    result.update(
                        token_ids=seen_tokens,
                        score_packets=packets,
                        raw_scores=raw_scores,
                        approved_token_ids=stream.approved if stream else immediate_released,
                        released_token_ids=stream.released if stream else immediate_released,
                    )
                yield encode(result)
            except asyncio.CancelledError:
                if stream is not None and stream.status == "open":
                    stream.cancel()
                raise
            except Exception as error:
                if stream is not None and stream.status == "open":
                    stream.cancel()
                result = {"type": "error", "request_id": request_id, "error": str(error)}
                if data.get("audit", False) and stream is not None:
                    result.update(
                        token_ids=seen_tokens,
                        approved_token_ids=stream.approved,
                        released_token_ids=stream.released,
                    )
                yield encode(result)
            finally:
                with suppress(Exception):
                    await iterator.aclose()
                if not engine_finished:
                    with suppress(Exception):
                        await engine.abort(request_id)

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/profile/start")
    async def start_profile():
        if not args.profile_dir or not args.enable_test_controls:
            raise HTTPException(404, "profiler is unavailable")
        await app.state.engine.start_profile(profile_prefix="guardrails", max_iterations=50)
        return {"status": "started"}

    @app.post("/profile/stop")
    async def stop_profile():
        if not args.profile_dir or not args.enable_test_controls:
            raise HTTPException(404, "profiler is unavailable")
        await app.state.engine.stop_profile()
        return {"status": "stopped"}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--mode", choices=("immediate", "consume", "compute", "observe", "strict"), required=True
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--server-keepalive-seconds", type=int, default=5)
    parser.add_argument("--server-fd-limit", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--num-gpu-blocks-override", type=int)
    parser.add_argument("--engine-stats", action="store_true")
    parser.add_argument("--cudagraph-metrics", action="store_true")
    parser.add_argument("--policy-threshold", type=float, default=0.7518286705017091)
    parser.add_argument("--allow-all-override", action="store_true")
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--compilation-mode", type=int, choices=(0, 3))
    parser.add_argument(
        "--cudagraph-mode", choices=("NONE", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE")
    )
    parser.add_argument("--enable-test-controls", action="store_true")
    parser.add_argument("--profile-dir")
    args = parser.parse_args()
    if not math.isfinite(args.policy_threshold) or not 0 <= args.policy_threshold <= 1:
        parser.error("policy threshold must be finite and between 0 and 1")
    if args.num_gpu_blocks_override is not None and args.num_gpu_blocks_override <= 0:
        parser.error("GPU block override must be positive")
    if args.server_keepalive_seconds < 1:
        parser.error("server keepalive must be positive")
    if args.server_fd_limit < 1:
        parser.error("server file-descriptor limit must be positive")
    if args.cudagraph_metrics and not args.engine_stats:
        parser.error("CUDA graph metrics require engine stats")
    expected_head = args.mode in ("compute", "observe", "strict")
    if (os.getenv("GUARDRAILS_VLLM", "0") == "1") != expected_head:
        parser.error("GUARDRAILS_VLLM must match the requested mode")
    if expected_head and (os.getenv("GUARDRAILS_OBSERVE", "1") == "1") != (args.mode != "compute"):
        parser.error("GUARDRAILS_OBSERVE must match the requested mode")
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard_limit != resource.RLIM_INFINITY and hard_limit < args.server_fd_limit:
        parser.error("server file-descriptor hard limit is too low")
    if soft_limit != resource.RLIM_INFINITY and soft_limit < args.server_fd_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (args.server_fd_limit, hard_limit))
    import uvicorn

    uvicorn.run(
        make_app(args),
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_keep_alive=args.server_keepalive_seconds,
    )


if __name__ == "__main__":
    main()
