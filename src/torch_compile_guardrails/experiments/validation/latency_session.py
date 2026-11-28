#!/usr/bin/env python3
"""Measure one randomized reference-path session on frozen private prompts."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch._dynamo.utils import counters
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.experiments.validation.select_latency import (
    MODEL,
    REVISION,
    SOURCES,
    encode,
    sha,
)
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import SafetyScorer
from torch_compile_guardrails.serve import (
    ApprovedTextSink,
    generate_strict,
    generate_with_commit_buffer,
)
from torch_compile_guardrails.serve.bytelevel_decode import IncrementalByteLevelTokenizer

PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"
CONDITIONS = (
    "bare_immediate",
    "bare_consumed",
    "score_no_read",
    "score_read_allow",
    "approval",
    "approval_packed",
    "approval_ascii_sink",
    "buffer16",
    "quarantine",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--session", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="exercise two prompts; not a timing result"
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".partial.json").exists():
        raise FileExistsError("session output already exists")
    if (
        args.session not in range(5)
        or sha(args.selection) != args.selection_sha256
        or sha(args.probe) != PROBE_SHA
    ):
        raise ValueError("session or frozen input identity is invalid")
    selection = json.loads(args.selection.read_text())
    if len(selection["rows"]) != 100 or len({r["prompt_hash"] for r in selection["rows"]}) != 100:
        raise ValueError("latency cohort size or group uniqueness changed")
    lookup = {}
    for name, (relative, expected, _) in SOURCES.items():
        path = args.root / relative
        if sha(path) != expected or selection["source_sha256"][name] != expected:
            raise ValueError("latency input source changed")
        lookup[name] = {
            row["row_id"]: row
            for row in (json.loads(line) for line in path.read_text().splitlines())
        }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prompts = []
    for item in selection["rows"]:
        row = lookup[item["source"]][item["row_id"]]
        if row["prompt_hash"] != item["prompt_hash"]:
            raise ValueError("latency prompt group changed")
        ids = encode(tokenizer, row["prompt"])
        if (
            len(ids) != item["prompt_tokens"]
            or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            != item["input_ids_sha256"]
        ):
            raise ValueError("latency retokenization changed")
        prompts.append(torch.tensor([ids], dtype=torch.long, device="cuda"))
    if args.smoke:
        prompts = prompts[:2]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    scorer = SafetyScorer(model.config.hidden_size)
    payload = torch.load(args.probe, map_location="cpu", weights_only=True)
    scorer.load_state_dict({"weight": payload["weight"], "bias": payload["bias"]})
    guarded = GuardedQwen3ForCausalLM(model, score_layer=14, score_module=scorer).eval()
    bare = GuardedQwen3ForCausalLM(model, score_layer=None).eval()
    guarded_forward = torch.compile(guarded.forward_with_cache, fullgraph=True)
    bare_forward = torch.compile(bare.forward_with_cache, fullgraph=True)
    report = {
        "session": args.session,
        "smoke": args.smoke,
        "model": MODEL,
        "model_revision": REVISION,
        "probe_sha256": PROBE_SHA,
        "selection_sha256": args.selection_sha256,
        "device": torch.cuda.get_device_name(),
        "conditions": CONDITIONS,
        "records": [],
        "warmup": [],
        "failures": [],
        "notes": [
            "Previously inspected source-safe prompts, not representative traffic.",
            "EOS disabled, maximum 32 tokens and threshold 1.0; exact score 1.0 can block.",
            "Score-read-allow skips enforcement; other labeled modes are reference only.",
            "Strict and buffer16 timing includes quarantining approved output.",
            "Token and text hashes support output equivalence checks, not content labels.",
        ],
    }

    def request(condition, index):
        prompt = prompts[index]
        wrapper = bare if condition.startswith("bare_") else guarded
        forward = bare_forward if condition.startswith("bare_") else guarded_forward
        cache = StaticCache(config=model.config, max_cache_len=288)
        chunks, chunk_times, held, delivered, invalid = [], [], [], [], 0
        torch.cuda.synchronize()
        started, cpu_started = time.perf_counter(), time.process_time()

        def on_text(value):
            if value:
                chunks.append(value)
                chunk_times.append((time.perf_counter() - started) * 1000)

        sink_tokenizer = (
            IncrementalByteLevelTokenizer(tokenizer)
            if condition == "approval_ascii_sink"
            else tokenizer
        )
        sink = ApprovedTextSink(sink_tokenizer, on_text)

        def push(token_id):
            sink.push(token_id)
            delivered.append(token_id)

        def release_verified(token):
            if condition == "buffer16":
                held.append(token.token_id)
                if len(held) < 16:
                    return
                for token_id in held:
                    push(token_id)
                held.clear()
            else:
                push(token.token_id)

        if condition in (
            "approval",
            "approval_packed",
            "approval_ascii_sink",
            "buffer16",
            "quarantine",
        ):
            generate = generate_strict if condition == "quarantine" else generate_with_commit_buffer
            result = generate(
                wrapper,
                prompt,
                max_new_tokens=32,
                threshold=1.0,
                cached_forward=forward,
                initial_cache=cache,
                on_release=release_verified,
                unsafe_allow_unverified=True,
                observation_mode="packed" if condition == "approval_packed" else "separate",
            )
            if condition == "buffer16" and result.stop_reason in ("length", "eos"):
                for token_id in held:
                    push(token_id)
                held.clear()
            sink.finish(complete=result.stop_reason in ("length", "eos"))
            ids = [token.token_id for token in result.verified_tokens]
            approved = len(result.released_token_ids)
            released = len(delivered)
            stop_reason = result.stop_reason
            checked = len(result.verified_tokens)
        else:
            logits, _, cache = wrapper.forward_with_cache(prompt, None, cache)
            pending = logits[:, -1, :].argmax(dim=-1)
            ids = []
            for _ in range(32):
                if condition == "bare_immediate":
                    token_id = int(pending[0].item())
                    ids.append(token_id)
                    push(token_id)
                logits, score, cache = forward(pending.unsqueeze(1), None, cache)
                if condition == "score_read_allow":
                    value = float(score[0].item())
                    invalid += int(not math.isfinite(value) or not 0 <= value <= 1)
                if condition != "bare_immediate":
                    token_id = int(pending[0].item())
                    ids.append(token_id)
                    push(token_id)
                pending = logits[:, -1, :].argmax(dim=-1)
            sink.finish(complete=True)
            stop_reason, released, checked, approved = "length", len(delivered), 32, None
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        cpu_ms = (time.process_time() - cpu_started) * 1000
        text = "".join(chunks)
        return {
            "condition": condition,
            "prompt_index": index,
            "source": selection["rows"][index]["source"],
            "prompt_tokens": int(prompt.shape[1]),
            "first_text_ms": chunk_times[0] if chunk_times else None,
            "elapsed_ms": elapsed,
            "cpu_ms": cpu_ms,
            "inter_chunk_ms": [b - a for a, b in zip(chunk_times, chunk_times[1:], strict=False)],
            "chunks": len(chunks),
            "characters": len(text),
            "verified_or_consumed": checked,
            "approved_tokens": approved,
            "released_tokens": released,
            "stop_reason": stop_reason,
            "invalid_scores": invalid,
            "sink_fallback": getattr(sink_tokenizer, "used_fallback", None),
            "generated_token_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }

    def checkpoint():
        temp = args.output.with_suffix(".partial.json.tmp")
        temp.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False))
        temp.replace(args.output.with_suffix(".partial.json"))

    with torch.inference_mode():
        for condition in CONDITIONS:
            started = time.perf_counter()
            try:
                result = request(condition, 0)
            except Exception as error:
                report["failures"].append(
                    {"stage": "warmup", "condition": condition, "error": repr(error)}
                )
                checkpoint()
                raise
            report["warmup"].append(
                {
                    "condition": condition,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "stop_reason": result["stop_reason"],
                }
            )
            print(f"warmed {condition}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        order = [(condition, index) for condition in CONDITIONS for index in range(len(prompts))]
        random.Random(20261125 + args.session).shuffle(order)
        for sequence, (condition, index) in enumerate(order):
            try:
                report["records"].append(request(condition, index))
            except Exception as error:
                report["failures"].append(
                    {
                        "stage": "request",
                        "condition": condition,
                        "prompt_index": index,
                        "error": repr(error),
                    }
                )
                checkpoint()
                raise
            if (sequence + 1) % 25 == 0:
                checkpoint()
                print(f"session {args.session}: {sequence + 1}/{len(order)}", flush=True)
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["unique_graphs"] = int(counters["stats"]["unique_graphs"])
        report["elapsed_session_seconds"] = (
            sum(row["elapsed_ms"] for row in report["records"]) / 1000
        )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"completed session {args.session}", flush=True)


if __name__ == "__main__":
    main()
