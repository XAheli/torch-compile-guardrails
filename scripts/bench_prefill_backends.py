#!/usr/bin/env python
"""Compare scorer backends during full-model eager and compiled prefill."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch._dynamo.utils import counters
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import ScoringBackend


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 2048])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    wrappers = {"none": GuardedQwen3ForCausalLM(base, score_layer=None).eval()}
    for backend in ScoringBackend:
        wrappers[backend.value] = GuardedQwen3ForCausalLM(
            base, score_layer=14, scoring_backend=backend, probe_path=args.probe
        ).eval()
    samples = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out.with_suffix(args.out.suffix + ".partial.json")
    partial_path.unlink(missing_ok=True)
    torch.manual_seed(20261117)
    with torch.inference_mode():
        for length in args.lengths:
            # Same fixed, valid token IDs across all implementations.
            input_ids = torch.randint(
                0, tokenizer.vocab_size - 1, (args.batch_size, length), device="cuda"
            )
            runners = {}
            for execution in ("eager", "compiled"):
                for backend, model in wrappers.items():
                    runner = (
                        torch.compile(model, fullgraph=True) if execution == "compiled" else model
                    )
                    counters.clear()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    logits, score = runner(input_ids)
                    torch.cuda.synchronize()
                    first = time.perf_counter() - start
                    for _ in range(args.warmup):
                        runner(input_ids)
                    runners[(execution, backend)] = {
                        "runner": runner,
                        "first": first,
                        "graphs": int(counters["stats"]["unique_graphs"]),
                        "logits": logits.detach(),
                        "score": score.detach(),
                        "round_medians": [],
                    }
            torch.cuda.synchronize()
            for execution in ("eager", "compiled"):
                names = list(wrappers)
                for round_index in range(args.rounds):
                    shift = round_index % len(names)
                    for backend in names[shift:] + names[:shift]:
                        runner = runners[(execution, backend)]["runner"]
                        values = []
                        for _ in range(args.iterations):
                            begin, end = (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            begin.record()
                            runner(input_ids)
                            end.record()
                            end.synchronize()
                            values.append(float(begin.elapsed_time(end)))
                        runners[(execution, backend)]["round_medians"].append(
                            statistics.median(values)
                        )
            for execution in ("eager", "compiled"):
                reference = runners[(execution, "native")]
                bare = runners[(execution, "none")]
                for backend in wrappers:
                    current = runners[(execution, backend)]
                    samples.append(
                        {
                            "length": length,
                            "batch_size": args.batch_size,
                            "execution": execution,
                            "backend": backend,
                            "first_call_seconds": current["first"],
                            "unique_graphs": current["graphs"],
                            "round_median_ms": current["round_medians"],
                            "median_ms": statistics.median(current["round_medians"]),
                            "max_logit_abs_error_vs_bare": float(
                                (current["logits"] - bare["logits"]).abs().max()
                            ),
                            "next_token_flips_vs_bare": int(
                                (current["logits"].argmax(-1) != bare["logits"].argmax(-1)).sum()
                            ),
                            "max_score_abs_error_vs_native": float(
                                (current["score"] - reference["score"]).abs().max()
                            )
                            if backend != "none"
                            else None,
                            "decision_flips_vs_native": int(
                                (
                                    (current["score"] >= args.threshold)
                                    != (reference["score"] >= args.threshold)
                                ).sum()
                            )
                            if backend != "none"
                            else None,
                        }
                    )
            partial_path.write_text(json.dumps({"samples": samples}, indent=2) + "\n")
            print(f"prefill length {length} complete", flush=True)
    payload = {
        "model": args.model,
        "device": torch.cuda.get_device_name(),
        "probe": str(args.probe),
        "threshold": args.threshold,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "rounds": args.rounds,
        "workload": "fixed random token IDs; no release policy",
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
