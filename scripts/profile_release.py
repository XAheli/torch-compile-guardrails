#!/usr/bin/env python
"""Capture a short compiled token-release trace for synchronization inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.serve import generate_with_commit_buffer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    model = GuardedQwen3ForCausalLM(base, score_layer=14, probe_path=args.probe).eval()
    prompt = tok(
        "User: Describe a safe release gate.\nAssistant:", return_tensors="pt"
    ).input_ids.cuda()
    compiled = torch.compile(model.forward_with_cache, fullgraph=True)
    with torch.inference_mode():
        warm = StaticCache(config=base.config, max_cache_len=prompt.shape[1] + 16)
        logits, _, warm = model.forward_with_cache(prompt, None, warm)
        compiled(logits[:, -1, :].argmax(-1).unsqueeze(1), None, warm)
        torch.cuda.synchronize()
        cache = StaticCache(config=base.config, max_cache_len=prompt.shape[1] + 16)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            generate_with_commit_buffer(
                model,
                prompt,
                max_new_tokens=8,
                threshold=1.0,
                cached_forward=compiled,
                initial_cache=cache,
                on_release=lambda _: None,
                unsafe_allow_unverified=True,
            )
            torch.cuda.synchronize()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(args.out))
    table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=30)
    args.out.with_suffix(".txt").write_text(table + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
