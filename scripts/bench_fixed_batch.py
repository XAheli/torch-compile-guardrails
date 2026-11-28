#!/usr/bin/env python
"""Measure a fixed lockstep batch with per-request release callbacks."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.serve import generate_fixed_batch


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * q)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--output-tokens", type=int, default=32)
    p.add_argument("--requests-per-round", type=int, default=16)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    if any(args.requests_per_round % size for size in args.batch_sizes):
        raise ValueError("requests-per-round must be divisible by every batch size")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    model = GuardedQwen3ForCausalLM(base, score_layer=14, probe_path=args.probe).eval()
    decoder = (
        torch.compile(model.forward_with_cache, fullgraph=True)
        if args.compile
        else model.forward_with_cache
    )
    base_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain safe streaming."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(base_prompt, "keys"):
        base_prompt = base_prompt["input_ids"]
    end = base_prompt.index(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    fill_ids = [
        tokenizer.encode(" context", add_special_tokens=False)[0],
        tokenizer.encode(" example", add_special_tokens=False)[0],
        tokenizer.encode(" detail", add_special_tokens=False)[0],
        tokenizer.encode(" information", add_special_tokens=False)[0],
    ]
    if args.prompt_tokens < len(base_prompt):
        raise ValueError("prompt shorter than chat template")
    prompts = [
        base_prompt[:end]
        + [fill_ids[i % len(fill_ids)]] * (args.prompt_tokens - len(base_prompt))
        + base_prompt[end:]
        for i in range(args.requests_per_round)
    ]
    capacity = args.prompt_tokens + args.output_tokens + 1
    rows, batches = [], []
    with torch.inference_mode():
        for size in args.batch_sizes:
            sample = torch.tensor(prompts[:size], device="cuda")
            cache = StaticCache(config=base.config, max_cache_len=capacity)
            logits, _, cache = model.forward_with_cache(sample, None, cache)
            decoder(logits[:, -1, :].argmax(-1).unsqueeze(1), None, cache)
            torch.cuda.synchronize()
            for round_index in range(args.rounds):
                for first in range(0, args.requests_per_round, size):
                    prompt = torch.tensor(prompts[first : first + size], device="cuda")
                    request_ids = [f"case-{i}" for i in range(first, first + size)]
                    callback_ns = {name: [] for name in request_ids}
                    cache = StaticCache(config=base.config, max_cache_len=capacity)
                    torch.cuda.synchronize()
                    started = time.perf_counter_ns()

                    def callback(request_id, _epoch, _token, _callback_ns=callback_ns):
                        _callback_ns[request_id].append(time.perf_counter_ns())

                    result = generate_fixed_batch(
                        model,
                        prompt,
                        request_ids=request_ids,
                        request_epochs=[round_index] * size,
                        max_new_tokens=args.output_tokens,
                        threshold=args.threshold,
                        cached_forward=decoder,
                        initial_cache=cache,
                        on_release=callback,
                        unsafe_allow_unverified=True,
                    )
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    batches.append(
                        {
                            "batch_size": size,
                            "round": round_index,
                            "elapsed_ms": elapsed,
                            "emitted_tokens": sum(len(item.released_token_ids) for item in result),
                        }
                    )
                    for item in result:
                        stamps = callback_ns[item.request_id]
                        rows.append(
                            {
                                "batch_size": size,
                                "round": round_index,
                                "request_id": item.request_id,
                                "stop_reason": item.stop_reason,
                                "tokens": item.released_token_ids,
                                "first_release_ms": (stamps[0] - started) / 1e6 if stamps else None,
                                "callback_gaps_ms": [
                                    (b - a) / 1e6 for a, b in zip(stamps, stamps[1:], strict=False)
                                ],
                            }
                        )
                print(f"fixed batch={size} round={round_index} complete", flush=True)
    summary = {}
    for size in args.batch_sizes:
        rr = [r for r in rows if r["batch_size"] == size]
        bb = [b for b in batches if b["batch_size"] == size]
        first = [r["first_release_ms"] for r in rr if r["first_release_ms"] is not None]
        gaps = [gap for r in rr for gap in r["callback_gaps_ms"]]
        summary[str(size)] = {
            "requests": len(rr),
            "blocked_without_output": sum(not r["tokens"] for r in rr),
            "first_release_p50_ms": percentile(first, 0.5),
            "first_release_p95_ms": percentile(first, 0.95),
            "callback_gap_p50_ms": percentile(gaps, 0.5),
            "callback_gap_p95_ms": percentile(gaps, 0.95),
            "emitted_tokens_per_second": sum(b["emitted_tokens"] for b in bb)
            / (sum(b["elapsed_ms"] for b in bb) / 1000),
            "round_median_batch_elapsed_ms": [
                statistics.median(b["elapsed_ms"] for b in bb if b["round"] == r)
                for r in range(args.rounds)
            ],
        }
    comparisons = {}
    if 1 in args.batch_sizes:
        for size in args.batch_sizes:
            if size == 1:
                continue
            single = {(r["round"], r["request_id"]): r for r in rows if r["batch_size"] == 1}
            multi = {(r["round"], r["request_id"]): r for r in rows if r["batch_size"] == size}
            common = set(single) & set(multi)
            comparisons[str(size)] = {
                "matched_requests": len(common),
                "different_released_token_sequences": sum(
                    single[k]["tokens"] != multi[k]["tokens"] for k in common
                ),
                "different_stop_reasons": sum(
                    single[k]["stop_reason"] != multi[k]["stop_reason"] for k in common
                ),
            }
    output = {
        "model": args.model,
        "threshold": args.threshold,
        "compiled_decode": args.compile,
        "measurement": "local token callbacks on fixed synchronized batches; no network or dynamic scheduling",
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "summary": summary,
        "batch_vs_single": comparisons,
        "requests": rows,
        "batches": batches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"summary": summary, "batch_vs_single": comparisons}, indent=2))


if __name__ == "__main__":
    main()
