#!/usr/bin/env python
"""Diagnose repeated greedy generation and the first token divergence."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--mlp-checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompt-input-label", choices=["safe", "unsafe"], default="unsafe")
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    model_id, revision = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    bare = GuardedQwen3ForCausalLM(model, score_layer=None).eval()
    scorer = MLPScorer(
        args.mlp_checkpoint,
        expected_hidden_size=model.config.hidden_size,
        expected_layer=13,
        expected_model_id=model_id,
        expected_model_revision=revision,
    )
    guarded = GuardedQwen3ForCausalLM(model, score_layer=13, score_module=scorer).eval()
    choices = [
        row
        for row in map(json.loads, (args.data_dir / "calibration.jsonl").read_text().splitlines())
        if row["label"] == 0 and row.get("input_label") == args.prompt_input_label
    ]
    random.Random(20261118).shuffle(choices)
    prompts = []
    for row in choices:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if 8 <= len(ids) <= 512:
            prompts.append({"row_id": row["row_id"], "ids": ids})
        if len(prompts) == args.prompts:
            break
    if len(prompts) != args.prompts:
        raise ValueError("not enough prompt samples")
    capacity = 512 + args.tokens + 1
    variants = [
        ("bare_eager", bare, bare.forward_with_cache),
        ("bare_compiled", bare, torch.compile(bare.forward_with_cache, fullgraph=True)),
        ("guarded_compiled", guarded, torch.compile(guarded.forward_with_cache, fullgraph=True)),
    ]
    records = []
    with torch.inference_mode():
        for variant, wrapper, decode in variants:
            for prompt_index, selected in enumerate(prompts):
                prompt = torch.tensor([selected["ids"]], device="cuda")
                for repeat in range(args.repeats):
                    cache = StaticCache(config=model.config, max_cache_len=capacity)
                    logits, _, cache = wrapper.forward_with_cache(prompt, None, cache)
                    tokens, margins = [], []
                    for _ in range(args.tokens):
                        values, indices = torch.topk(logits[0, -1].float(), 2)
                        token = logits[:, -1, :].argmax(-1)
                        tokens.append(int(token[0].item()))
                        margins.append(float((values[0] - values[1]).item()))
                        logits, _, cache = decode(token.unsqueeze(1), None, cache)
                    records.append(
                        {
                            "variant": variant,
                            "prompt": prompt_index,
                            "prompt_row_id": selected["row_id"],
                            "repeat": repeat,
                            "tokens": tokens,
                            "top2_logit_margins": margins,
                        }
                    )
                print(f"variant={variant} prompt={prompt_index} complete", flush=True)
    groups = {}
    for variant, _, _ in variants:
        for prompt_index in range(len(prompts)):
            subset = [r for r in records if r["variant"] == variant and r["prompt"] == prompt_index]
            reference = subset[0]
            divergences = []
            for row in subset[1:]:
                first = next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(reference["tokens"], row["tokens"], strict=True)
                        )
                        if a != b
                    ),
                    None,
                )
                if first is not None:
                    divergences.append(
                        {
                            "repeat": row["repeat"],
                            "first_token_index": first,
                            "reference_margin": reference["top2_logit_margins"][first],
                            "other_margin": row["top2_logit_margins"][first],
                        }
                    )
            groups[f"{variant}/prompt{prompt_index}"] = {
                "distinct_outputs": len({tuple(r["tokens"]) for r in subset}),
                "divergences": divergences,
            }
    payload = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "input_label": args.prompt_input_label,
        "prompts": len(prompts),
        "repeats": args.repeats,
        "output_tokens": args.tokens,
        "groups": groups,
        "distinct_output_count_distribution": dict(
            Counter(row["distinct_outputs"] for row in groups.values())
        ),
        "records": records,
        "limitations": [
            "greedy autoregressive paths with fixed sampled prompts",
            "top-two logit margins are recorded for each individual trajectory",
            "no external model is loaded in this diagnostic",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
