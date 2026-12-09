#!/usr/bin/env python
"""Compare saved vLLM score packets against the HF reference on fixed tokens."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, StaticCache

from torch_compile_guardrails.integrations.vllm.scorer import SyntheticScorer
from torch_compile_guardrails.models.qwen3 import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring.mlp import MLPScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--probe", default="synthetic")
    parser.add_argument("--probe-sha256")
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    records = [row for row in records if row["status"] == "ok"][: args.limit]
    if not records:
        raise ValueError("no successful audit records")
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    if args.probe == "synthetic":
        scorer = SyntheticScorer()
    else:
        if hashlib.sha256(Path(args.probe).read_bytes()).hexdigest() != args.probe_sha256:
            raise ValueError("probe SHA256 does not match")
        scorer = MLPScorer(
            args.probe,
            expected_hidden_size=base.config.hidden_size,
            expected_layer=args.layer,
        )
    model = GuardedQwen3ForCausalLM(base, score_layer=args.layer, score_module=scorer).eval()
    forward = model.forward_with_cache
    if args.compile:
        forward = torch.compile(forward, fullgraph=True)
    pairs = []
    with torch.inference_mode():
        for row in records:
            prompt = row["prompt_ids"]
            tokens = row["token_ids"]
            packets = row["packets"]
            cache = StaticCache(config=base.config, max_cache_len=len(prompt) + len(tokens) + 1)
            for i, (token, absolute_position, score) in enumerate(packets):
                ids = prompt if i == 0 else [tokens[i - 1]]
                if token != ids[-1] or absolute_position != len(prompt) - 1 + i:
                    raise ValueError("saved score packet is not aligned with its token")
                _, hf_score, cache = forward(torch.tensor([ids], device="cuda"), None, cache)
                reference = float(hf_score.item())
                pairs.append(
                    {
                        "request": row["index"],
                        "position": absolute_position,
                        "token_id": token,
                        "hf_score": reference,
                        "vllm_score": score,
                        "abs_error": abs(reference - score),
                        "decision_flip": (reference >= args.threshold) != (score >= args.threshold),
                    }
                )
    errors = sorted(row["abs_error"] for row in pairs)
    report = {
        "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
        "model": args.model,
        "probe": args.probe,
        "probe_sha256": args.probe_sha256,
        "layer": args.layer,
        "compile": args.compile,
        "threshold": args.threshold,
        "requests": len(records),
        "positions": len(pairs),
        "max_abs_error": max(errors),
        "mean_abs_error": statistics.mean(errors),
        "p99_abs_error": errors[int((len(errors) - 1) * 0.99)],
        "decision_flips": sum(row["decision_flip"] for row in pairs),
        "pairs": pairs,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
