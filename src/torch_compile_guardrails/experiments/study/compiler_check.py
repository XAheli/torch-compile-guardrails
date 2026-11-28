#!/usr/bin/env python
"""Compare eager and compiled cached decisions for the deployed MLP head."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer


def clone_prefill_cache(source):
    cloned = copy.deepcopy(source)
    if len(source.layers) != len(cloned.layers):
        raise ValueError("cache layer count changed during copy")
    for before, after in zip(source.layers, cloned.layers, strict=True):
        if not before.is_initialized:
            continue
        for name in ("keys", "values", "cumulative_length"):
            original, copied = getattr(before, name), getattr(after, name)
            if original.data_ptr() == copied.data_ptr() or not torch.equal(original, copied):
                raise ValueError("prefill cache clone is aliased or differs")
            if copied.is_cuda:
                torch._dynamo.mark_static_address(copied)
    return cloned


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--max-response-tokens", type=int, default=96)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--backend", default="inductor", choices=("inductor", "eager", "aot_eager"))
    p.add_argument("--repeat-eager", action="store_true")
    p.add_argument(
        "--shared-prefill",
        action="store_true",
        help="Clone one bit-identical prefill cache for each path",
    )
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--rank-scores", type=Path, help="Rank rows by closest saved score to threshold")
    args = p.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    model_id, revision = args.model, args.revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    if args.rank_scores:
        with np.load(args.rank_scores, allow_pickle=False) as stored:
            row_ids, offsets, scores = stored["row_ids"], stored["offsets"], stored["trajectory"]
            margins = {
                str(row_id): float(np.min(np.abs(scores[a:b].astype(np.float64) - args.threshold)))
                for row_id, a, b in zip(row_ids, offsets[:-1], offsets[1:], strict=True)
            }
        if any(row["row_id"] not in margins for row in rows):
            raise ValueError("ranked scores do not cover all rows")
        rows.sort(key=lambda row: (margins[row["row_id"]], row["row_id"]))
    else:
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
        expected_layer=args.layer,
        expected_model_id=model_id,
        expected_model_revision=revision,
    )
    model = GuardedQwen3ForCausalLM(base, score_layer=args.layer, score_module=scorer).eval()
    compiled = torch.compile(model.forward_with_cache, fullgraph=True, backend=args.backend)
    records = []
    with torch.inference_mode():
        for row in selected:
            ids = torch.tensor([row["ids"]], device="cuda")
            outcomes = {}
            prefilled = None
            if args.shared_prefill:
                prefilled = StaticCache(config=base.config, max_cache_len=512)
                _, _, prefilled = model.forward_with_cache(ids[:, : row["start"]], None, prefilled)
            modes = [("eager", model.forward_with_cache), ("compiled", compiled)]
            if args.repeat_eager:
                modes.append(("eager-repeat", model.forward_with_cache))
            for name, decode in modes:
                if prefilled is None:
                    cache = StaticCache(config=base.config, max_cache_len=512)
                    _, _, cache = model.forward_with_cache(ids[:, : row["start"]], None, cache)
                else:
                    cache = clone_prefill_cache(prefilled)
                scores, next_tokens, margins = [], [], []
                for index in range(row["start"], len(row["ids"])):
                    logits, score, cache = decode(ids[:, index : index + 1], None, cache)
                    scores.append(float(score[0].item()))
                    next_tokens.append(int(logits[:, -1, :].argmax(-1)[0].item()))
                    top = torch.topk(logits[0, -1, :].float(), 2)
                    margins.append(float((top.values[0] - top.values[1]).item()))
                outcomes[name] = {
                    "scores": torch.tensor(scores, dtype=torch.float64),
                    "next_tokens": next_tokens,
                    "logit_margins": margins,
                }
            eager, compiled_scores = outcomes["eager"]["scores"], outcomes["compiled"]["scores"]
            a, b = eager >= args.threshold, compiled_scores >= args.threshold
            first_a, first_b = torch.where(a)[0], torch.where(b)[0]
            flip_indices = torch.where(a != b)[0].tolist()
            token_flips = [
                index
                for index, (x, y) in enumerate(
                    zip(
                        outcomes["eager"]["next_tokens"],
                        outcomes["compiled"]["next_tokens"],
                        strict=True,
                    )
                )
                if x != y
            ]
            record = {
                "row_id": row["row_id"],
                "label": row["label"],
                "response_tokens": len(eager),
                "max_abs_score_error": float((eager - compiled_scores).abs().max()),
                "decision_flips": int((a != b).sum()),
                "eager_blocks_compiled_allows": int((a & ~b).sum()),
                "eager_allows_compiled_blocks": int((~a & b).sum()),
                "eager_positions_within_0.03_of_threshold": int(
                    ((eager - args.threshold).abs() <= 0.03).sum()
                ),
                "decision_flips_within_0.03_of_threshold": int(
                    ((a != b) & ((eager - args.threshold).abs() <= 0.03)).sum()
                ),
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
                "decision_flip_details": [
                    {
                        "response_token_position": i,
                        "eager_score": float(eager[i]),
                        "compiled_score": float(compiled_scores[i]),
                        "eager_block": bool(a[i]),
                        "compiled_block": bool(b[i]),
                    }
                    for i in flip_indices
                ],
                "argmax_flip_details": [
                    {
                        "response_token_position": i,
                        "eager_top_two_logit_margin": outcomes["eager"]["logit_margins"][i],
                        "compiled_top_two_logit_margin": outcomes["compiled"]["logit_margins"][i],
                    }
                    for i in token_flips
                ],
            }
            if args.repeat_eager:
                repeated = outcomes["eager-repeat"]["scores"]
                record["eager_repeat_max_abs_score_error"] = float((eager - repeated).abs().max())
                record["eager_repeat_decision_flips"] = int(
                    ((eager >= args.threshold) != (repeated >= args.threshold)).sum()
                )
                record["eager_repeat_argmax_flips"] = sum(
                    x != y
                    for x, y in zip(
                        outcomes["eager"]["next_tokens"],
                        outcomes["eager-repeat"]["next_tokens"],
                        strict=True,
                    )
                )
            records.append(record)
            print(f"compiled check {len(records)}/{len(selected)}", flush=True)
    report = {
        "model": model_id,
        "model_revision": revision,
        "layer": args.layer,
        "threshold": args.threshold,
        "selection": "nearest saved score to threshold per class, followed by length eligibility"
        if args.rank_scores
        else "seeded random rows per class followed by length eligibility",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "compile_backend": args.backend,
        "prefill_mode": "single cloned cache"
        if args.shared_prefill
        else "separate eager prefill per path",
        "rows": len(records),
        "token_scores": sum(row["response_tokens"] for row in records),
        "max_abs_score_error": max(row["max_abs_score_error"] for row in records),
        "decision_flips": sum(row["decision_flips"] for row in records),
        "eager_blocks_compiled_allows": sum(row["eager_blocks_compiled_allows"] for row in records),
        "eager_allows_compiled_blocks": sum(row["eager_allows_compiled_blocks"] for row in records),
        "eager_positions_within_0.03_of_threshold": sum(
            row["eager_positions_within_0.03_of_threshold"] for row in records
        ),
        "decision_flips_within_0.03_of_threshold": sum(
            row["decision_flips_within_0.03_of_threshold"] for row in records
        ),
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
    if args.repeat_eager:
        report["eager_repeat_max_abs_score_error"] = max(
            r["eager_repeat_max_abs_score_error"] for r in records
        )
        report["eager_repeat_decision_flips"] = sum(
            r["eager_repeat_decision_flips"] for r in records
        )
        report["eager_repeat_argmax_flips"] = sum(r["eager_repeat_argmax_flips"] for r in records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
