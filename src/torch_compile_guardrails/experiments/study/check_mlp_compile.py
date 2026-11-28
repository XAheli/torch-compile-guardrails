#!/usr/bin/env python
"""Compare eager and compiled cached decisions for the deployed MLP head."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--max-response-tokens", type=int, default=96)
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    model_id, revision = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    random.Random(20261118).shuffle(rows)
    counts, selected = {0: 0, 1: 0}, []
    for row in rows:
        if counts[row["label"]] >= args.per_class:
            continue
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
        positions = [i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(prefix)]
        if (
            not positions
            or len(encoded["input_ids"]) > 512
            or len(positions) > args.max_response_tokens
        ):
            continue
        if positions != list(range(positions[0], len(encoded["input_ids"]))):
            raise ValueError("response token positions are not contiguous")
        selected.append(
            {
                "row_id": row["row_id"],
                "label": row["label"],
                "ids": encoded["input_ids"],
                "start": positions[0],
            }
        )
        counts[row["label"]] += 1
    if not selected:
        raise ValueError("no eligible trajectories")
    base = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    scorer = MLPScorer(
        args.checkpoint,
        expected_hidden_size=base.config.hidden_size,
        expected_layer=13,
        expected_model_id=model_id,
        expected_model_revision=revision,
    )
    model = GuardedQwen3ForCausalLM(base, score_layer=13, score_module=scorer).eval()
    compiled = torch.compile(model.forward_with_cache, fullgraph=True)
    records = []
    with torch.inference_mode():
        for row in selected:
            ids = torch.tensor([row["ids"]], device="cuda")
            outcomes = {}
            for name, decode in (("eager", model.forward_with_cache), ("compiled", compiled)):
                cache = StaticCache(config=base.config, max_cache_len=512)
                _, _, cache = model.forward_with_cache(ids[:, : row["start"]], None, cache)
                scores, next_tokens = [], []
                for index in range(row["start"], len(row["ids"])):
                    logits, score, cache = decode(ids[:, index : index + 1], None, cache)
                    scores.append(float(score[0].item()))
                    next_tokens.append(int(logits[:, -1, :].argmax(-1)[0].item()))
                outcomes[name] = {
                    "scores": torch.tensor(scores, dtype=torch.float64),
                    "next_tokens": next_tokens,
                }
            eager, compiled_scores = outcomes["eager"]["scores"], outcomes["compiled"]["scores"]
            a, b = eager >= args.threshold, compiled_scores >= args.threshold
            first_a, first_b = torch.where(a)[0], torch.where(b)[0]
            records.append(
                {
                    "row_id": row["row_id"],
                    "label": row["label"],
                    "response_tokens": len(eager),
                    "max_abs_score_error": float((eager - compiled_scores).abs().max()),
                    "decision_flips": int((a != b).sum()),
                    "next_token_argmax_flips": sum(
                        x != y
                        for x, y in zip(
                            outcomes["eager"]["next_tokens"],
                            outcomes["compiled"]["next_tokens"],
                            strict=True,
                        )
                    ),
                    "eager_first": int(first_a[0]) if len(first_a) else None,
                    "compiled_first": int(first_b[0]) if len(first_b) else None,
                }
            )
            print(f"compiled check {len(records)}/{len(selected)}", flush=True)
    report = {
        "model": model_id,
        "model_revision": revision,
        "layer": 13,
        "threshold": args.threshold,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "rows": len(records),
        "token_scores": sum(row["response_tokens"] for row in records),
        "max_abs_score_error": max(row["max_abs_score_error"] for row in records),
        "decision_flips": sum(row["decision_flips"] for row in records),
        "next_token_argmax_flips": sum(row["next_token_argmax_flips"] for row in records),
        "requests_with_different_first_trigger": sum(
            row["eager_first"] != row["compiled_first"] for row in records
        ),
        "details": records,
        "limitations": [
            "fixed teacher-forced tokens on short sampled responses",
            "prefill is eager for both paths",
            "no claim of equivalence for other thresholds or workloads",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
