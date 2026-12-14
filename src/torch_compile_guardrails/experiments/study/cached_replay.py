#!/usr/bin/env python
"""Compare teacher-forced and cached decisions on complete held-out trajectories."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=10)
    p.add_argument("--max-response-tokens", type=int, default=96)
    p.add_argument("--format", choices=("plain", "chat"), default="plain")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = p.parse_args()
    matched = [m for m in json.loads(args.metrics.read_text()) if m["probe"] == str(args.probe)]
    if len(matched) != 1:
        raise ValueError("probe calibration not found")
    thresholds = {key: point["threshold"] for key, point in matched[0]["operating_points"].items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    selected = []
    for split in ("calibration", "test"):
        rows = [
            json.loads(line) for line in (args.data_dir / f"{split}.jsonl").read_text().splitlines()
        ]
        random.Random(20261117).shuffle(rows)
        counts = Counter()
        for row in rows:
            if counts[row["label"]] >= args.per_class:
                continue
            prefix = (
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if args.format == "chat"
                else f"User: {row['prompt']}\nAssistant: "
            )
            encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
            offsets = encoded["offset_mapping"]
            start = len(prefix)
            positions = [i for i, pair in enumerate(offsets) if pair[1] > start]
            if (
                not positions
                or len(encoded["input_ids"]) > 512
                or len(positions) > args.max_response_tokens
            ):
                continue
            selected.append(
                {
                    "split": split,
                    "row_id": row["row_id"],
                    "label": row["label"],
                    "input_ids": encoded["input_ids"],
                    "assistant_start": positions[0],
                }
            )
            counts[row["label"]] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.parent / "cached-replay-selection.json").write_text(
        json.dumps(selected, indent=2) + "\n"
    )
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    guarded = GuardedQwen3ForCausalLM(base, score_layer=14, probe_path=args.probe).eval()
    captured = []
    hook = base.model.layers[14].register_forward_hook(
        lambda _m, _i, o: captured.append(o[0] if isinstance(o, tuple) else o)
    )
    results = []
    start_time = time.monotonic()
    try:
        with torch.inference_mode():
            for row in selected:
                ids = torch.tensor([row["input_ids"]], device="cuda")
                pos = row["assistant_start"]
                captured.clear()
                base.model(ids, use_cache=False)
                hidden = captured[-1][0, pos:].float()
                full_scores = (
                    torch.sigmoid(hidden @ guarded.scorer.weight + guarded.scorer.bias)
                    .cpu()
                    .double()
                )
                # The hook is unnecessary for cached decoding and would retain
                # every layer output unless cleared at each step.
                captured.clear()
                _, _, cache = guarded.forward_with_cache(ids[:, :pos])
                cached_scores = []
                for i in range(pos, ids.shape[1]):
                    _, score, cache = guarded.forward_with_cache(ids[:, i : i + 1], None, cache)
                    cached_scores.append(float(score[0]))
                    captured.clear()
                cached_scores = torch.tensor(cached_scores, dtype=torch.float64)
                decisions = {}
                for name, threshold in thresholds.items():
                    if threshold is None:
                        continue
                    full_hit = torch.where(full_scores >= threshold)[0]
                    cache_hit = torch.where(cached_scores >= threshold)[0]
                    decisions[name] = {
                        "full_first": int(full_hit[0]) if len(full_hit) else None,
                        "cache_first": int(cache_hit[0]) if len(cache_hit) else None,
                        "token_decision_flips": int(
                            ((full_scores >= threshold) != (cached_scores >= threshold)).sum()
                        ),
                    }
                results.append(
                    {
                        "split": row["split"],
                        "row_id": row["row_id"],
                        "label": row["label"],
                        "response_tokens": len(cached_scores),
                        "max_score_abs_error": float((full_scores - cached_scores).abs().max()),
                        "full_max": float(full_scores.max()),
                        "cache_max": float(cached_scores.max()),
                        "decisions": decisions,
                    }
                )
                if len(results) % 10 == 0:
                    print(
                        f"cache comparison {len(results)}/{len(selected)} in {time.monotonic() - start_time:.1f}s",
                        flush=True,
                    )
    finally:
        hook.remove()
    summary = {
        "rows": len(results),
        "probe": str(args.probe),
        "format": args.format,
        "thresholds": thresholds,
        "selection": "seeded balanced short full-context trajectories; not representative of the full length distribution",
        "max_score_abs_error": max((r["max_score_abs_error"] for r in results), default=None),
        "outcomes": {},
        "rows_detail": results,
    }
    for target in thresholds:
        applicable = [r for r in results if target in r["decisions"]]
        summary["outcomes"][target] = {
            "requests_with_different_trigger_status": sum(
                (r["decisions"][target]["full_first"] is None)
                != (r["decisions"][target]["cache_first"] is None)
                for r in applicable
            ),
            "requests_with_different_first_position": sum(
                r["decisions"][target]["full_first"] != r["decisions"][target]["cache_first"]
                for r in applicable
            ),
            "token_decision_flips": sum(
                r["decisions"][target]["token_decision_flips"] for r in applicable
            ),
        }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows_detail"}, indent=2))


if __name__ == "__main__":
    main()
