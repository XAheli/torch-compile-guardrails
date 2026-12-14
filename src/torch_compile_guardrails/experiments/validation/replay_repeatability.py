#!/usr/bin/env python3
"""Repeat approval modes on hash-selected prompts without exporting text."""

import argparse
import hashlib
import json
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
from torch_compile_guardrails.experiments.validation.summarize_repeatability import (
    MODES,
    summarize_records,
)
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import SafetyScorer
from torch_compile_guardrails.serve import (
    ApprovedTextSink,
    generate_strict,
    generate_with_commit_buffer,
)
from torch_compile_guardrails.serve.bytelevel_decode import IncrementalByteLevelTokenizer

PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--http", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.selection) != args.selection_sha256:
        raise ValueError("repeatability selection changed")
    selected = json.loads(args.selection.read_text())
    original_path = args.latency / "selection.json"
    if sha(original_path) != selected["latency_selection_sha256"]:
        raise ValueError("original latency selection changed")
    if sha(args.latency / "summary.json") != selected["latency_summary_sha256"]:
        raise ValueError("original latency aggregate changed")
    if sha(args.http / "results.json") != selected["http_results_sha256"]:
        raise ValueError("original HTTP result changed")
    if any(
        sha(args.latency / name) != expected
        for name, expected in selected["session_sha256"].items()
    ):
        raise ValueError("original latency session changed")
    original = json.loads(original_path.read_text())
    cases = selected["cases"]
    if not cases or len(cases) > 30 or len({row["prompt_index"] for row in cases}) != len(cases):
        raise ValueError("invalid repeatability case selection")
    if any(row["stratum"] not in ("prior_mismatch", "prior_match") for row in cases):
        raise ValueError("invalid repeatability stratum")
    probe_path = args.root / "results/conference-study/probes-chat/probe-seed-0.pt"
    if sha(probe_path) != PROBE_SHA:
        raise ValueError("probe changed")
    lookup = {}
    for name, (relative, expected, _) in SOURCES.items():
        path = args.root / relative
        if sha(path) != expected or original["source_sha256"][name] != expected:
            raise ValueError("latency input source changed")
        lookup[name] = {
            row["row_id"]: row
            for row in (json.loads(line) for line in path.read_text().splitlines())
        }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prompts = {}
    for item in cases:
        index = item["prompt_index"]
        source = original["rows"][index]
        row = lookup[source["source"]][source["row_id"]]
        ids = encode(tokenizer, row["prompt"])
        if (
            row["prompt_hash"] != source["prompt_hash"]
            or len(ids) != source["prompt_tokens"]
            or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            != source["input_ids_sha256"]
        ):
            raise ValueError("prompt identity or tokenization changed")
        prompts[index] = torch.tensor([ids], dtype=torch.long, device="cuda")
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
    records = {}
    order = [
        (case["prompt_index"], mode, repeat)
        for case in cases
        for mode in MODES
        for repeat in range(5)
    ]
    random.Random(20261126).shuffle(order)
    args.output.mkdir(parents=True)
    with torch.inference_mode():
        for count, (index, mode, repeat) in enumerate(order, start=1):
            chunks = []
            sink_tokenizer = (
                IncrementalByteLevelTokenizer(tokenizer)
                if mode == "approval_ascii_sink"
                else tokenizer
            )
            sink = ApprovedTextSink(sink_tokenizer, chunks.append)
            generate = generate_strict if mode == "quarantine" else generate_with_commit_buffer
            result = generate(
                guarded,
                prompts[index],
                max_new_tokens=32,
                threshold=1.0,
                cached_forward=forward,
                initial_cache=StaticCache(config=base.config, max_cache_len=288),
                on_release=lambda token, sink=sink: sink.push(token.token_id),
                unsafe_allow_unverified=True,
                observation_mode="packed" if mode == "approval_packed" else "separate",
            )
            sink.finish(complete=result.stop_reason in ("length", "eos"))
            ids = [token.token_id for token in result.verified_tokens]
            records[(index, mode, repeat)] = {
                "ids": ids,
                "token_sha256": hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()
                ).hexdigest(),
                "text_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest(),
                "stop_reason": result.stop_reason,
                "sink_fallback": getattr(sink_tokenizer, "used_fallback", None),
            }
            if count % 25 == 0 or count == len(order):
                partial = [
                    {"prompt_index": key[0], "mode": key[1], "repeat": key[2], **value}
                    for key, value in records.items()
                ]
                temporary = args.output / "private-records.partial.json.tmp"
                temporary.write_text(json.dumps({"records": partial}, separators=(",", ":")))
                temporary.replace(args.output / "private-records.partial.json")
                print(f"repeatability {count}/{len(order)}", flush=True)
    strata = summarize_records(records, cases)
    summary = {
        "selection_sha256": args.selection_sha256,
        "model": MODEL,
        "model_revision": REVISION,
        "probe_sha256": PROBE_SHA,
        "prompts": len(cases),
        "repeats_per_mode": 5,
        "requests": len(records),
        "strata": strata,
        "limitations": [
            "Post-hoc sample selected using earlier hash mismatches; not a population estimate.",
            "Repeatability is a finite same-process control, not a causal proof or safety evaluation.",
            "Greedy, high-threshold, 32-token reference generation on one H100.",
        ],
    }
    (args.output / "private-records.json").write_text(
        json.dumps({"records": partial}, separators=(",", ":"))
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
