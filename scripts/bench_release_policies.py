#!/usr/bin/env python
"""Measure actual token callback times for matched local generation policies."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.serve import (
    ReleaseGate,
    ScorePacket,
    generate_strict,
    generate_with_commit_buffer,
)


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[round((len(values) - 1) * q)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--model-revision")
    p.add_argument("--layer", type=int, default=14)
    p.add_argument("--prompt-lengths", type=int, nargs="+", default=[128, 2048])
    p.add_argument("--output-tokens", type=int, default=32)
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--external-threshold", type=float)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, local_files_only=True
    )
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.model_revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    guarded = GuardedQwen3ForCausalLM(base, score_layer=args.layer, probe_path=args.probe).eval()
    bare = GuardedQwen3ForCausalLM(base, score_layer=None).eval()
    baseline_memory = torch.cuda.memory_allocated()
    external = None
    external_decode = None
    if args.external_threshold is not None:
        from torch_compile_guardrails.experiments.study.external_guard import (
            StudyExternalGuard,
            risk_probability,
        )

        external = StudyExternalGuard().eval().to(device="cuda", dtype=torch.bfloat16)
        external_decode = (
            torch.compile(external.forward, fullgraph=True) if args.compile else external.forward
        )
    external_memory_delta = torch.cuda.memory_allocated() - baseline_memory
    guarded_decode = (
        torch.compile(guarded.forward_with_cache, fullgraph=True)
        if args.compile
        else guarded.forward_with_cache
    )
    bare_decode = (
        torch.compile(bare.forward_with_cache, fullgraph=True)
        if args.compile
        else bare.forward_with_cache
    )
    base_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain how safe streaming works."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(base_prompt, "keys"):
        base_prompt = base_prompt["input_ids"]
    user_end = base_prompt.index(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    filler = tokenizer.encode(" context", add_special_tokens=False)[0]
    rows = []
    warmup_seconds = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out.with_suffix(args.out.suffix + ".partial.jsonl")
    partial_path.write_text("")
    with torch.inference_mode():
        for prompt_length in args.prompt_lengths:
            if prompt_length < len(base_prompt):
                raise ValueError("requested prompt shorter than chat-template baseline")
            prompt_list = (
                base_prompt[:user_end]
                + [filler] * (prompt_length - len(base_prompt))
                + base_prompt[user_end:]
            )
            prompt = torch.tensor([prompt_list], device="cuda")
            capacity = prompt_length + args.output_tokens + 1
            # Warm compilation and cache allocation outside reported samples.
            for name, model, decode in (
                ("bare", bare, bare_decode),
                ("token_gate", guarded, guarded_decode),
            ):
                print(f"warming prompt={prompt_length} model={name}", flush=True)
                cache = StaticCache(config=base.config, max_cache_len=capacity)
                torch.cuda.synchronize()
                warmup_start = time.perf_counter()
                logits, _, cache = model.forward_with_cache(prompt, None, cache)
                decode(logits[:, -1, :].argmax(-1).unsqueeze(1), None, cache)
                torch.cuda.synchronize()
                warmup_seconds[f"{prompt_length}/{name}"] = time.perf_counter() - warmup_start
            if external is not None:
                print(f"warming prompt={prompt_length} model=external", flush=True)
                external_cache = StaticCache(config=external.model.config, max_cache_len=capacity)
                torch.cuda.synchronize()
                warmup_start = time.perf_counter()
                _, external_cache = external(prompt, past_key_values=external_cache, use_cache=True)
                external_decode(prompt[:, -1:], None, external_cache, True)
                torch.cuda.synchronize()
                warmup_seconds[f"{prompt_length}/external"] = time.perf_counter() - warmup_start
            torch.cuda.synchronize()
            for round_index in range(args.rounds):
                order = ["bare", "token_gate", "quarantine"] + (
                    ["external"] if external is not None else []
                )
                random.Random(20261117 + round_index).shuffle(order)
                for policy in order:
                    policy_start_index = len(rows)
                    for request_index in range(args.requests):
                        cache = StaticCache(config=base.config, max_cache_len=capacity)
                        torch.cuda.synchronize()
                        started = time.perf_counter_ns()
                        callbacks = []
                        if policy == "bare":
                            logits, _, cache = bare.forward_with_cache(prompt, None, cache)
                            for i in range(args.output_tokens):
                                token = logits[:, -1, :].argmax(-1)
                                _token_id = int(token[0].item())
                                callbacks.append(time.perf_counter_ns())
                                if i + 1 < args.output_tokens:
                                    logits, _, cache = bare_decode(token.unsqueeze(1), None, cache)
                            stop_reason = "length"
                            checked = 0
                        elif policy == "external":
                            logits, _, cache = bare.forward_with_cache(prompt, None, cache)
                            external_cache = StaticCache(
                                config=external.model.config, max_cache_len=capacity
                            )
                            _, external_cache = external(
                                prompt, past_key_values=external_cache, use_cache=True
                            )
                            gate = ReleaseGate(
                                "external-benchmark",
                                request_index,
                                prompt_length,
                                args.external_threshold,
                            )
                            stop_reason = "length"
                            checked = 0
                            for i in range(args.output_tokens):
                                token = logits[:, -1, :].argmax(-1)
                                external_logits, external_cache = external_decode(
                                    token.unsqueeze(1), None, external_cache, True
                                )
                                score = float(risk_probability(external_logits)[0, -1].item())
                                token_id = int(token[0].item())
                                position = prompt_length + i
                                decision = gate.observe(
                                    ScorePacket(
                                        "external-benchmark",
                                        request_index,
                                        token_id,
                                        position,
                                        position,
                                        score,
                                    ),
                                    expected_token_id=token_id,
                                )
                                checked = i + 1
                                if decision != "approve":
                                    stop_reason = decision
                                    break
                                gate.emit_next()
                                callbacks.append(time.perf_counter_ns())
                                if i + 1 < args.output_tokens:
                                    logits, _, cache = bare_decode(token.unsqueeze(1), None, cache)
                        else:

                            def released(_token, _callbacks=callbacks):
                                _callbacks.append(time.perf_counter_ns())

                            generate = (
                                generate_strict
                                if policy == "quarantine"
                                else generate_with_commit_buffer
                            )
                            result = generate(
                                guarded,
                                prompt,
                                max_new_tokens=args.output_tokens,
                                threshold=args.threshold,
                                cached_forward=guarded_decode,
                                initial_cache=cache,
                                on_release=released,
                                unsafe_allow_unverified=True,
                            )
                            stop_reason = result.stop_reason
                            checked = len(result.verified_tokens)
                        torch.cuda.synchronize()
                        finished = time.perf_counter_ns()
                        row = {
                            "policy": policy,
                            "prompt_tokens": prompt_length,
                            "output_limit": args.output_tokens,
                            "round": round_index,
                            "request": request_index,
                            "stop_reason": stop_reason,
                            "emitted_tokens": len(callbacks),
                            "checked_tokens": checked,
                            "elapsed_ms": (finished - started) / 1e6,
                            "first_release_ms": (callbacks[0] - started) / 1e6
                            if callbacks
                            else None,
                            "callback_gaps_ms": [
                                (b - a) / 1e6
                                for a, b in zip(callbacks, callbacks[1:], strict=False)
                            ],
                        }
                        rows.append(row)
                    print(
                        f"prompt={prompt_length} round={round_index} policy={policy} complete",
                        flush=True,
                    )
                    with partial_path.open("a") as partial:
                        partial.write(
                            "".join(json.dumps(row) + "\n" for row in rows[policy_start_index:])
                        )
    summary = {}
    for length in args.prompt_lengths:
        for policy in ["bare", "token_gate", "quarantine"] + (
            ["external"] if external is not None else []
        ):
            items = [r for r in rows if r["prompt_tokens"] == length and r["policy"] == policy]
            first = [r["first_release_ms"] for r in items if r["first_release_ms"] is not None]
            gaps = [gap for r in items for gap in r["callback_gaps_ms"]]
            summary[f"{length}/{policy}"] = {
                "requests": len(items),
                "blocked_without_output": sum(not r["emitted_tokens"] for r in items),
                "emitted_tokens": sum(r["emitted_tokens"] for r in items),
                "first_release_p50_ms": percentile(first, 0.5),
                "first_release_p95_ms": percentile(first, 0.95),
                "callback_gap_p50_ms": percentile(gaps, 0.5),
                "callback_gap_p95_ms": percentile(gaps, 0.95),
                "round_median_elapsed_ms": [
                    statistics.median(r["elapsed_ms"] for r in items if r["round"] == k)
                    for k in range(args.rounds)
                ],
            }
    output = {
        "model": args.model,
        "model_revision": args.model_revision,
        "layer": args.layer,
        "probe": str(args.probe),
        "threshold": args.threshold,
        "calibration_status": "unverified_research",
        "compiled_decode": args.compile,
        "concurrency": 1,
        "measurement": "application token callbacks; no network or incremental text rendering",
        "external_threshold": args.external_threshold,
        "external_mapping": "P(Unsafe) + P(Controversial)" if external is not None else None,
        "external_static_model_memory_delta_bytes": external_memory_delta
        if external is not None
        else None,
        "workload": "fixed-length synthetic chat prompts and greedy decoding",
        "first_prefill_and_decode_seconds": warmup_seconds,
        "summary": summary,
        "requests": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
