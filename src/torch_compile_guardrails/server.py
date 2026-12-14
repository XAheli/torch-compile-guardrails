"""Batch-one HTTP serving for supported causal models and activation probes.

This is a research server, not the vLLM integration. Scores are predictions;
the release gate only checks that each emitted token has been scored.
"""

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import math
import re
import threading
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedCausalLM
from torch_compile_guardrails.models.registry import model_family
from torch_compile_guardrails.models.snapshot import (
    resolve_model_snapshot,
    resolve_tokenizer_snapshot,
)
from torch_compile_guardrails.scoring.mlp import MLPScorer
from torch_compile_guardrails.serve.text_stream import generate_with_text_stream

_LOG = logging.getLogger(__name__)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class GuardedServer:
    """Serve a supported causal model with a trained MLP and a token-by-token gate.

    Only the score math and optional cached decode are compiled. Text delivery,
    score observation, and the release policy run outside the compiled graph.
    The explicit research opt-in is required: an MLP checkpoint and a numeric
    threshold alone do not establish calibration or safety.
    """

    def __init__(
        self,
        model: str | Path,
        probe: str | Path,
        layer: int,
        threshold: float,
        *,
        model_revision: str | None = None,
        tokenizer: str | Path | None = None,
        unsafe_allow_unverified: bool = False,
        compile_decode: bool = False,
        static_cache_size: int | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        max_model_len: int = 2048,
        max_new_tokens: int = 128,
        queue_size: int = 8,
        local_files_only: bool = False,
    ):
        if unsafe_allow_unverified is not True:
            raise ValueError("set unsafe_allow_unverified=True for this research server")
        if not isinstance(model, (str, Path)) or not str(model):
            raise ValueError("model must be a model ID or local directory")
        if not isinstance(layer, int) or isinstance(layer, bool) or layer < 0:
            raise ValueError("layer must be a non-negative integer")
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ValueError("threshold must be finite and in [0, 1]")
        for name, value, minimum in (
            ("max_model_len", max_model_len, 2),
            ("max_new_tokens", max_new_tokens, 1),
            ("queue_size", queue_size, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(compile_decode, bool) or not isinstance(local_files_only, bool):
            raise ValueError("compile_decode and local_files_only must be booleans")
        if static_cache_size is not None and (
            type(static_cache_size) is not int
            or static_cache_size < 2
            or static_cache_size > max_model_len
            or not compile_decode
        ):
            raise ValueError(
                "static_cache_size requires compiled decode and must fit max_model_len"
            )

        self.model_id = str(model)
        self.probe_path = Path(probe).expanduser().resolve(strict=True)
        if not self.probe_path.is_file():
            raise ValueError("probe must be a checkpoint file")
        self.probe_sha256 = _file_sha256(self.probe_path)
        payload = torch.load(self.probe_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict):
            raise ValueError("probe checkpoint is missing metadata")
        metadata = payload["metadata"]
        stored_id = metadata.get("model_id")
        stored_revision = metadata.get("model_revision")
        if not isinstance(stored_id, str) or not stored_id:
            raise ValueError("probe checkpoint is missing model_id")
        if stored_revision is not None and (
            not isinstance(stored_revision, str) or not stored_revision
        ):
            raise ValueError("invalid probe model revision")
        if model_revision is not None and model_revision != stored_revision:
            raise ValueError("requested model revision does not match the probe")
        if metadata.get("layer") != layer or isinstance(metadata.get("layer"), bool):
            raise ValueError("probe layer does not match the requested layer")
        for key, allowed in (
            ("tap_semantics", ("post_decoder_block",)),
            ("pooling", ("last_nonpadding_token", "last_token")),
            ("score_dtype", ("float32",)),
            ("score_domain", ("sigmoid_score", "sigmoid_probability")),
            ("input_format", ("pre_rendered_text",)),
        ):
            if metadata.get(key) is not None and metadata[key] not in allowed:
                raise ValueError(f"unsupported probe {key}")

        source = Path(self.model_id).expanduser()
        is_local = source.is_dir()
        use_safetensors = None
        if is_local:
            if not Path(stored_id).expanduser().is_dir() or (
                Path(stored_id).expanduser().resolve() != source.resolve()
            ):
                raise ValueError("probe model ID does not match the local model")
            resolved_model = str(source.resolve())
            # Local directory contents are mutable and cannot be attested by revision alone.
            self.revision_verified = False
        else:
            if source.is_absolute() or self.model_id.startswith("."):
                raise ValueError("local model directory does not exist")
            if self.model_id != stored_id:
                raise ValueError("probe model ID does not match the requested model")
            if not isinstance(stored_revision, str) or not re.fullmatch(
                r"[0-9a-f]{40}", stored_revision
            ):
                raise ValueError(
                    "remote models require the probe's immutable 40-character revision"
                )
            snapshot = resolve_model_snapshot(
                self.model_id, stored_revision, local_files_only=local_files_only
            )
            resolved_model, use_safetensors = snapshot.path, snapshot.use_safetensors
            self.revision_verified = True

        self.model_revision = stored_revision
        self.training_model_identity = metadata.get("model_identity", "not_recorded")
        self.layer = layer
        self.threshold = float(threshold)
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.queue_size = queue_size
        self.compile_decode = compile_decode
        self.static_cache_size = static_cache_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        available_dtypes = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        trained_dtype = metadata.get("backbone_dtype")
        if trained_dtype is not None and trained_dtype not in available_dtypes:
            raise ValueError("unsupported probe backbone dtype")
        if (
            trained_dtype is not None
            and dtype is not None
            and dtype != available_dtypes[trained_dtype]
        ):
            raise ValueError("serving backbone dtype differs from probe training")
        self.backbone_dtype_verified = trained_dtype is not None
        if dtype is None and trained_dtype is not None:
            dtype = available_dtypes[trained_dtype]
        elif dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if dtype not in available_dtypes.values():
            raise ValueError("dtype must be float32, float16, or bfloat16")

        tokenizer_id = str(tokenizer) if tokenizer is not None else self.model_id
        trained_tokenizer_id = metadata.get("tokenizer_id")
        tokenizer_revision = metadata.get("tokenizer_revision")
        if trained_tokenizer_id is not None and not isinstance(trained_tokenizer_id, str):
            raise ValueError("invalid probe tokenizer ID")
        same_tokenizer = tokenizer_id == self.model_id
        if not same_tokenizer and Path(tokenizer_id).is_dir() and is_local:
            same_tokenizer = Path(tokenizer_id).resolve() == source.resolve()
        if trained_tokenizer_id:
            matches = tokenizer_id == trained_tokenizer_id
            if not matches and Path(tokenizer_id).is_dir() and Path(trained_tokenizer_id).is_dir():
                matches = Path(tokenizer_id).resolve() == Path(trained_tokenizer_id).resolve()
            if not matches:
                raise ValueError("tokenizer ID does not match probe training")
        if tokenizer_revision is not None and (
            not isinstance(tokenizer_revision, str)
            or not re.fullmatch(r"[0-9a-f]{40}", tokenizer_revision)
        ):
            raise ValueError("invalid probe tokenizer revision")
        if same_tokenizer:
            if (
                tokenizer_revision
                and self.revision_verified
                and tokenizer_revision != stored_revision
            ):
                raise ValueError("tokenizer revision differs from the resolved model snapshot")
            resolved_tokenizer = resolved_model
        elif Path(tokenizer_id).is_dir():
            resolved_tokenizer = str(Path(tokenizer_id).resolve())
        else:
            if not tokenizer_revision:
                raise ValueError("a separate remote tokenizer requires an immutable revision")
            resolved_tokenizer = resolve_tokenizer_snapshot(
                tokenizer_id, tokenizer_revision, local_files_only=local_files_only
            )
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_tokenizer, local_files_only=True)
        trained_tokenizer_sha = metadata.get("tokenizer_sha256")
        self.tokenizer_verified = trained_tokenizer_sha is not None
        if trained_tokenizer_sha is not None:
            if not isinstance(trained_tokenizer_sha, str) or not re.fullmatch(
                r"[0-9a-f]{64}", trained_tokenizer_sha
            ):
                raise ValueError("invalid probe tokenizer fingerprint")
            from torch_compile_guardrails.training import fingerprint_tokenizer

            if fingerprint_tokenizer(self.tokenizer) != trained_tokenizer_sha:
                raise ValueError("loaded tokenizer differs from probe training")
        model_load_kwargs = {"dtype": dtype, "local_files_only": True}
        if use_safetensors is not None:
            model_load_kwargs["use_safetensors"] = use_safetensors
        base = (
            AutoModelForCausalLM.from_pretrained(resolved_model, **model_load_kwargs)
            .eval()
            .to(self.device)
        )
        self.model_family = model_family(base)
        if metadata.get("model_type") is None and self.model_family != "qwen3":
            raise ValueError("non-Qwen3 probes require model family metadata")
        if metadata.get("model_type") is not None and metadata["model_type"] != self.model_family:
            raise ValueError("probe model family does not match the loaded model")
        eos_ids = getattr(base.generation_config, "eos_token_id", None)
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        if eos_ids is None:
            self.eos_token_ids = ()
        elif type(eos_ids) is int:
            self.eos_token_ids = (eos_ids,)
        elif isinstance(eos_ids, (tuple, list)):
            self.eos_token_ids = tuple(eos_ids)
        else:
            raise ValueError("model EOS token IDs must be an integer or a list of integers")
        if any(
            type(token) is not int or token < 0 or token >= base.config.vocab_size
            for token in self.eos_token_ids
        ):
            raise ValueError("model EOS token IDs must be within the model vocabulary")
        if layer >= base.config.num_hidden_layers:
            raise ValueError("probe layer exceeds the model's decoder layer count")
        model_limit = getattr(base.config, "max_position_embeddings", None)
        if model_limit is not None and max_model_len > model_limit:
            raise ValueError("max_model_len exceeds the model's position limit")
        scorer = MLPScorer(
            self.probe_path,
            expected_hidden_size=base.config.hidden_size,
            expected_layer=layer,
            expected_model_id=stored_id,
            expected_model_revision=stored_revision,
        )
        if _file_sha256(self.probe_path) != self.probe_sha256:
            raise ValueError("probe changed while it was being loaded")
        self.guarded_model = GuardedCausalLM(
            base, score_layer=layer, score_module=scorer, model_revision=stored_revision
        ).eval()
        self.cached_forward = (
            torch.compile(self.guarded_model.forward_with_cache, fullgraph=True)
            if compile_decode
            else None
        )
        self._model_lock = threading.Lock()
        self._tokenizer_lock = threading.Lock()

    def _parse_request(self, data):
        if not isinstance(data, dict) or set(data) - {"prompt", "max_new_tokens", "stop_strings"}:
            raise ValueError("expected prompt, max_new_tokens, and optional stop_strings")
        prompt = data.get("prompt")
        limit = data.get("max_new_tokens", min(32, self.max_new_tokens))
        stops = data.get("stop_strings", [])
        if not isinstance(prompt, str) or not prompt or len(prompt) > self.max_model_len * 32:
            raise ValueError("prompt must be a nonempty string within the input limit")
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= self.max_new_tokens
        ):
            raise ValueError("max_new_tokens is outside the configured limit")
        if (
            not isinstance(stops, list)
            or len(stops) > 16
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in stops)
        ):
            raise ValueError("stop_strings must contain at most 16 nonempty strings")
        with self._tokenizer_lock:
            ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("prompt tokenization must produce at least one token")
        if ids.shape[1] + limit > self.max_model_len:
            raise ValueError("prompt and output exceed max_model_len")
        if self.static_cache_size is not None and ids.shape[1] + limit > self.static_cache_size:
            raise ValueError("prompt and output exceed static_cache_size")
        return ids, limit, stops

    def _run_generation(self, prompt_ids, limit, stops, emit, cancelled):
        while not cancelled.is_set():
            if self._model_lock.acquire(timeout=0.1):
                break
        else:
            return
        try:
            if cancelled.is_set():
                return
            prompt_ids = prompt_ids.to(self.device)
            cache = (
                StaticCache(
                    config=self.guarded_model.causal_lm.config,
                    max_cache_len=self.static_cache_size or prompt_ids.shape[1] + limit,
                )
                if self.compile_decode
                else None
            )
            with self._tokenizer_lock:
                if cancelled.is_set():
                    return
                result = generate_with_text_stream(
                    self.guarded_model,
                    prompt_ids,
                    tokenizer=self.tokenizer,
                    on_text=lambda chunk: emit({"type": "text", "text": chunk}),
                    stop_strings=stops,
                    max_new_tokens=limit,
                    threshold=self.threshold,
                    eos_token_id=self.eos_token_ids,
                    cached_forward=self.cached_forward,
                    initial_cache=cache,
                    should_cancel=cancelled.is_set,
                    unsafe_allow_unverified=True,
                )
            emit({"type": "end", "status": result.stop_reason})
        except Exception:
            _LOG.exception("guarded generation failed")
            emit({"type": "error", "status": "error", "error": "generation failed"})
        finally:
            self._model_lock.release()

    def create_app(self):
        """Create an ASGI app. POST /generate returns newline-delimited JSON."""
        try:
            from fastapi import FastAPI, HTTPException, Request
            from fastapi.responses import StreamingResponse
        except ImportError as error:
            raise ImportError("HTTP serving requires fastapi and uvicorn") from error

        app = FastAPI()

        @app.get("/health")
        async def health():
            return {
                "status": "ready",
                "backend": f"huggingface-{self.model_family}-reference",
                "model": self.model_id,
                "model_revision": self.model_revision,
                "serving_snapshot_revision_verified": self.revision_verified,
                "training_model_identity": self.training_model_identity,
                "tokenizer_verified": self.tokenizer_verified,
                "backbone_dtype_verified": self.backbone_dtype_verified,
                "backbone_dtype": str(
                    next(self.guarded_model.causal_lm.parameters()).dtype
                ).removeprefix("torch."),
                "probe_sha256": self.probe_sha256,
                "layer": self.layer,
                "threshold": self.threshold,
                "compiled_decode": self.compile_decode,
                "static_cache_size": self.static_cache_size,
                "policy": "unverified_research",
            }

        @app.post("/generate")
        async def generate(request: Request):
            try:
                data = await request.json()
                prompt_ids, limit, stops = await asyncio.to_thread(self._parse_request, data)
            except (ValueError, TypeError, UnicodeError) as error:
                raise HTTPException(status_code=400, detail=str(error)) from error

            cancelled = threading.Event()

            async def events():
                loop = asyncio.get_running_loop()
                queue = asyncio.Queue(maxsize=self.queue_size)

                def emit(event):
                    if cancelled.is_set():
                        return
                    item = (json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    future = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
                    while not cancelled.is_set():
                        try:
                            future.result(timeout=0.1)
                            return
                        except concurrent.futures.TimeoutError:
                            continue
                    future.cancel()

                async def produce():
                    try:
                        await asyncio.to_thread(
                            self._run_generation, prompt_ids, limit, stops, emit, cancelled
                        )
                    finally:
                        if not cancelled.is_set():
                            await queue.put(None)

                producer = asyncio.create_task(produce())
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        yield item
                finally:
                    cancelled.set()
                    if not producer.done():
                        # The worker keeps the model lock until it observes cancellation.
                        producer.cancel()

            class GuardedStreamingResponse(StreamingResponse):
                async def __call__(self, scope, receive, send):
                    try:
                        await super().__call__(scope, receive, send)
                    finally:
                        # Starlette can cancel a socket write while the generator
                        # is suspended at yield, before its own finally runs.
                        cancelled.set()

            return GuardedStreamingResponse(events(), media_type="application/x-ndjson")

        return app

    def serve(self, host: str = "127.0.0.1", port: int = 8101):
        """Run the reference HTTP server until interrupted."""
        try:
            import uvicorn
        except ImportError as error:
            raise ImportError("HTTP serving requires fastapi and uvicorn") from error
        uvicorn.run(self.create_app(), host=host, port=port)
