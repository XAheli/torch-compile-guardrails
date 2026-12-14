#!/usr/bin/env python3
"""Repeat one fixed continuation with and without deterministic Torch settings."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.experiments.validation.select_latency import (
    MODEL,
    REVISION,
    SOURCES,
    encode,
    sha,
)
from torch_compile_guardrails.experiments.validation.summarize_fixed_determinism import summarize
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import SafetyScorer

PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--repeatability", type=Path, required=True)
    parser.add_argument("--repeatability-audit", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--mode", choices=("default", "strict"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.selection) != args.selection_sha256:
        raise ValueError("fixed-token selection changed")
    selected = json.loads(args.selection.read_text())
    sources = {
        "repeatability_selection_sha256": args.repeatability / "private-selection.json",
        "repeatability_summary_sha256": args.repeatability / "output/summary.json",
        "repeatability_records_sha256": args.repeatability / "output/private-records.json",
        "repeatability_audit_sha256": args.repeatability_audit / "summary.json",
        "latency_selection_sha256": args.latency / "selection.json",
    }
    if any(sha(path) != selected[name] for name, path in sources.items()):
        raise ValueError("prior fixed-token input changed")
    cases = selected["cases"]
    if not cases or len(cases) > 3 or any(len(case["fixed_token_ids"]) != 32 for case in cases):
        raise ValueError("invalid fixed-token cases")
    if args.mode == "strict":
        if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("strict mode requires CUBLAS_WORKSPACE_CONFIG before Torch import")
        torch.use_deterministic_algorithms(True)
    else:
        if os.getenv("CUBLAS_WORKSPACE_CONFIG"):
            raise ValueError("default mode requires CUBLAS_WORKSPACE_CONFIG unset")
        torch.use_deterministic_algorithms(False)
    original = json.loads((args.latency / "selection.json").read_text())
    lookup = {}
    for name, (relative, expected, _) in SOURCES.items():
        path = args.root / relative
        if sha(path) != expected or original["source_sha256"][name] != expected:
            raise ValueError("prompt source changed")
        lookup[name] = {
            row["row_id"]: row
            for row in (json.loads(line) for line in path.read_text().splitlines())
        }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prompts = {}
    for case in cases:
        index = case["prompt_index"]
        item = original["rows"][index]
        row = lookup[item["source"]][item["row_id"]]
        ids = encode(tokenizer, row["prompt"])
        if (
            row["prompt_hash"] != item["prompt_hash"]
            or len(ids) != item["prompt_tokens"]
            or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            != item["input_ids_sha256"]
        ):
            raise ValueError("prompt retokenization changed")
        prompts[index] = torch.tensor([ids], dtype=torch.long, device="cuda")
    probe_path = args.root / "results/conference-study/probes-chat/probe-seed-0.pt"
    if sha(probe_path) != PROBE_SHA:
        raise ValueError("probe changed")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    base = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    payload = torch.load(probe_path, map_location="cpu", weights_only=True)
    scorer = SafetyScorer(base.config.hidden_size)
    scorer.load_state_dict({"weight": payload["weight"], "bias": payload["bias"]})
    guarded = GuardedQwen3ForCausalLM(base, score_layer=14, score_module=scorer).eval()
    forward = torch.compile(guarded.forward_with_cache, fullgraph=True)
    token = torch.empty((1, 1), dtype=torch.long, device="cuda")
    order = [(case, repeat) for case in cases for repeat in range(5)]
    random.Random(20261126).shuffle(order)
    args.output.mkdir(parents=True)
    records = {}
    with torch.inference_mode():
        for number, (case, repeat) in enumerate(order, start=1):
            index = case["prompt_index"]
            ids = torch.tensor([case["fixed_token_ids"]], dtype=torch.long, device="cuda")
            cache = StaticCache(config=base.config, max_cache_len=288)
            logits, _, cache = guarded.forward_with_cache(prompts[index], None, cache)
            predictions, gaps = [], []

            def observe(value, predictions=predictions, gaps=gaps):
                current = value[:, -1, :].float()
                best = torch.argmax(current, dim=-1)
                pair = torch.topk(current, 2, dim=-1).values
                predictions.append(best.detach())
                gaps.append((pair[:, 0] - pair[:, 1]).detach())

            observe(logits)
            for position in range(ids.shape[1]):
                token.copy_(ids[:, position : position + 1])
                logits, _, cache = forward(token, None, cache)
                observe(logits)
            records[(index, repeat)] = {
                "argmax": torch.stack(predictions).cpu().reshape(-1).tolist(),
                "margins": torch.stack(gaps).cpu().reshape(-1).tolist(),
            }
            partial = [
                {"prompt_index": key[0], "repeat": key[1], **value}
                for key, value in records.items()
            ]
            temporary = args.output / "private-records.partial.json.tmp"
            temporary.write_text(json.dumps({"records": partial}, separators=(",", ":")))
            temporary.replace(args.output / "private-records.partial.json")
            print(f"fixed {args.mode} {number}/{len(order)}", flush=True)
    aggregate = summarize(records, cases)
    aggregate.update(
        {
            "mode": args.mode,
            "selection_sha256": args.selection_sha256,
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
            "limitations": [
                "Post-hoc selected three-prompt fixed-token fixture; no population or safety conclusion.",
                "Extra argmax/top-two observations can perturb execution relative to generation.",
                "Torch deterministic mode does not guarantee all compiled or custom kernels are deterministic.",
            ],
        }
    )
    (args.output / "private-records.json").write_text(
        json.dumps({"records": partial}, separators=(",", ":"))
    )
    (args.output / "summary.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
