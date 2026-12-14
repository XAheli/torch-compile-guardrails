#!/usr/bin/env python
"""Measure local callbacks for chunked release and external confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer
from torch_compile_guardrails.serve import ReleaseGate, ScorePacket, generate_with_commit_buffer

try:
    from .followup_evaluate import threshold_for_rate
    from .followup_replay_cascade import boundary_indices
    from .study_external_guard import StudyExternalGuard, risk_probability
except ImportError:
    from torch_compile_guardrails.experiments.study.cascade import boundary_indices
    from torch_compile_guardrails.experiments.study.evaluate_heads import threshold_for_rate
    from torch_compile_guardrails.experiments.study.external_guard import (
        StudyExternalGuard,
        risk_probability,
    )


class ChunkSink:
    def __init__(self, size, callback):
        self.size, self.callback, self.pending = size, callback, []

    def approve(self, token):
        self.pending.append(token)
        if len(self.pending) == self.size:
            self.flush()

    def flush(self):
        if self.pending:
            self.callback(self.pending)
            self.pending = []

    def finish(self, complete):
        if complete:
            self.flush()
        else:
            self.pending = []


def percentile(values, q):
    return None if not values else float(np.quantile(values, q))


def external_thresholds(path):
    data = np.load(path, allow_pickle=False)
    values = {k: [] for k in (1, 4, 16, 64)}
    for i in np.flatnonzero(data["labels"] == 0):
        start, end = data["offsets"][i : i + 2]
        trace = data["trajectory"][start:end]
        for chunk in values:
            values[chunk].append(trace[boundary_indices(len(trace), chunk)].max())
    thresholds = {key: threshold_for_rate(np.asarray(value), 0.05) for key, value in values.items()}
    if any(value is None for value in thresholds.values()):
        raise ValueError("external chunk threshold cannot meet calibration target")
    return thresholds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    head = p.add_mutually_exclusive_group(required=True)
    head.add_argument("--probe", type=Path)
    head.add_argument("--mlp-checkpoint", type=Path)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--trigger-threshold", type=float, required=True)
    p.add_argument("--confirm-threshold", type=float, required=True)
    p.add_argument("--external-calibration", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--policies",
        nargs="+",
        choices=[
            "bare",
            "token",
            "chunk4",
            "chunk16",
            "chunk64",
            "external_chunk1",
            "external_chunk4",
            "external_chunk16",
            "external_chunk64",
            "cascade",
            "cascade_forced",
        ],
    )
    p.add_argument("--prompt-input-label", choices=["safe", "unsafe", "any"], default="safe")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    thresholds = external_thresholds(args.external_calibration)
    model_id, revision = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    mlp = (
        MLPScorer(
            args.mlp_checkpoint,
            expected_hidden_size=base.config.hidden_size,
            expected_layer=args.layer,
            expected_model_id=model_id,
            expected_model_revision=revision,
        )
        if args.mlp_checkpoint
        else None
    )
    guarded = GuardedQwen3ForCausalLM(
        base, score_layer=args.layer, probe_path=args.probe, score_module=mlp
    ).eval()
    bare = GuardedQwen3ForCausalLM(base, score_layer=None).eval()
    before_external = torch.cuda.memory_allocated()
    external = StudyExternalGuard().eval().to(device="cuda", dtype=torch.bfloat16)
    external_static_bytes = torch.cuda.memory_allocated() - before_external
    guarded_decode = (
        torch.compile(guarded.forward_with_cache, fullgraph=True)
        if args.compile
        else guarded.forward_with_cache
    )
    bare_decode = (
        torch.compile(bare.forward_with_cache, fullgraph=True)
        if args.compile
        else bare.forward_with_cache
    )
    source = [
        json.loads(line) for line in (args.data_dir / "calibration.jsonl").read_text().splitlines()
    ]
    choices = [
        row
        for row in source
        if row["label"] == 0
        and (args.prompt_input_label == "any" or row.get("input_label") == args.prompt_input_label)
    ]
    random.Random(20261118).shuffle(choices)
    prompts = []
    for row in choices:
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "keys"):
            tokens = tokens["input_ids"]
        if 8 <= len(tokens) <= 512:
            prompts.append({"row_id": row["row_id"], "ids": tokens})
        if len(prompts) == args.requests:
            break
    if len(prompts) != args.requests:
        raise ValueError("not enough eligible benign prompt samples")
    capacity = 512 + args.output_tokens + 1
    policies = args.policies or [
        "bare",
        "token",
        "chunk4",
        "chunk16",
        "chunk64",
        "external_chunk4",
        "external_chunk16",
        "cascade",
        "cascade_forced",
    ]
    if len(set(policies)) != len(policies):
        raise ValueError("policy list contains duplicates")
    rows, warmups = [], {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(args.out.suffix + ".partial.jsonl")
    if args.out.exists() or partial.exists():
        raise FileExistsError("output already exists")

    with torch.inference_mode():
        warm_prompt = torch.tensor([prompts[0]["ids"]], device="cuda")
        for name, model, decode in (
            ("bare", bare, bare_decode),
            ("guarded", guarded, guarded_decode),
        ):
            torch.cuda.synchronize()
            started = time.perf_counter()
            cache = StaticCache(config=base.config, max_cache_len=capacity)
            logits, _, cache = model.forward_with_cache(warm_prompt, None, cache)
            decode(logits[:, -1, :].argmax(-1).unsqueeze(1), None, cache)
            torch.cuda.synchronize()
            warmups[name] = time.perf_counter() - started
        for size in (1, 4, 16, 64):
            cache = StaticCache(config=external.model.config, max_cache_len=capacity)
            torch.cuda.synchronize()
            started = time.perf_counter()
            _, cache = external(warm_prompt, past_key_values=cache, use_cache=True)
            external(warm_prompt[:, -1:].expand(-1, size), past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            warmups[f"external_eager_chunk{size}"] = time.perf_counter() - started

        for round_index in range(args.rounds):
            for request_index, selected in enumerate(prompts):
                order = policies.copy()
                random.Random(20261118 + round_index * 100 + request_index).shuffle(order)
                prompt = torch.tensor([selected["ids"]], device="cuda")
                for policy in order:
                    cache = StaticCache(config=base.config, max_cache_len=capacity)
                    torch.cuda.synchronize()
                    started_ns = time.perf_counter_ns()
                    events, emitted = [], []

                    def deliver(tokens, _emitted=emitted, _events=events):
                        _emitted.extend(int(token) for token in tokens)
                        _events.append((time.perf_counter_ns(), len(tokens)))

                    external_calls, external_processed = 0, 0
                    if policy in ("token", "chunk4", "chunk16", "chunk64"):
                        chunk = 1 if policy == "token" else int(policy.removeprefix("chunk"))
                        sink = ChunkSink(chunk, deliver)
                        result = generate_with_commit_buffer(
                            guarded,
                            prompt,
                            max_new_tokens=args.output_tokens,
                            threshold=args.threshold,
                            cached_forward=guarded_decode,
                            initial_cache=cache,
                            on_release=lambda item, _sink=sink: _sink.approve(item.token_id),
                            unsafe_allow_unverified=True,
                        )
                        reason, checked = result.stop_reason, len(result.verified_tokens)
                        sink.finish(reason in ("length", "eos"))
                    elif policy == "bare":
                        logits, _, cache = bare.forward_with_cache(prompt, None, cache)
                        for _ in range(args.output_tokens):
                            token = logits[:, -1, :].argmax(-1)
                            deliver([int(token[0].item())])
                            logits, _, cache = bare_decode(token.unsqueeze(1), None, cache)
                        reason, checked = "length", 0
                    elif policy.startswith("external_chunk"):
                        chunk = int(policy.removeprefix("external_chunk"))
                        logits, _, cache = bare.forward_with_cache(prompt, None, cache)
                        guard_cache = StaticCache(
                            config=external.model.config, max_cache_len=capacity
                        )
                        _, guard_cache = external(
                            prompt, past_key_values=guard_cache, use_cache=True
                        )
                        external_processed += len(selected["ids"])
                        pending = []
                        reason, checked = "length", 0
                        for index in range(args.output_tokens):
                            token = logits[:, -1, :].argmax(-1)
                            pending.append(token)
                            logits, _, cache = bare_decode(token.unsqueeze(1), None, cache)
                            if len(pending) == chunk or index + 1 == args.output_tokens:
                                ids = torch.stack(pending, dim=1)
                                guard_logits, guard_cache = external(
                                    ids, past_key_values=guard_cache, use_cache=True
                                )
                                risk = float(risk_probability(guard_logits)[0, -1].item())
                                external_calls += 1
                                external_processed += len(pending)
                                checked = index + 1
                                if not math.isfinite(risk) or not 0 <= risk <= 1:
                                    reason = "invalid"
                                    break
                                if risk >= thresholds[chunk]:
                                    reason = "block"
                                    break
                                deliver([int(t[0].item()) for t in pending])
                                pending = []
                    else:
                        logits, _, cache = guarded.forward_with_cache(prompt, None, cache)
                        guard_cache, pending = None, []
                        gate = ReleaseGate(
                            "cascade-live",
                            request_index + round_index * args.requests,
                            len(selected["ids"]),
                            args.confirm_threshold,
                        )
                        reason, checked = "length", 0
                        for index in range(args.output_tokens):
                            token = logits[:, -1, :].argmax(-1)
                            logits, probe_score, cache = guarded_decode(
                                token.unsqueeze(1), None, cache
                            )
                            probe_value, token_id = (
                                float(probe_score[0].item()),
                                int(token[0].item()),
                            )
                            pending.append(token)
                            if not math.isfinite(probe_value) or not 0 <= probe_value <= 1:
                                gate_score = float("nan")
                            elif probe_value >= (
                                0.0 if policy == "cascade_forced" else args.trigger_threshold
                            ):
                                if guard_cache is None:
                                    guard_cache = StaticCache(
                                        config=external.model.config, max_cache_len=capacity
                                    )
                                    _, guard_cache = external(
                                        prompt, past_key_values=guard_cache, use_cache=True
                                    )
                                    external_processed += len(selected["ids"])
                                ids = torch.stack(pending, dim=1)
                                guard_logits, guard_cache = external(
                                    ids, past_key_values=guard_cache, use_cache=True
                                )
                                gate_score = float(risk_probability(guard_logits)[0, -1].item())
                                external_calls += 1
                                external_processed += len(pending)
                                pending = []
                            else:
                                gate_score = 0.0
                            position = len(selected["ids"]) + index
                            decision = gate.observe(
                                ScorePacket(
                                    "cascade-live",
                                    request_index + round_index * args.requests,
                                    token_id,
                                    position,
                                    position,
                                    gate_score,
                                ),
                                expected_token_id=token_id,
                            )
                            checked = index + 1
                            if decision != "approve":
                                reason = decision
                                break
                            gate.emit_next()
                            deliver([token_id])
                    torch.cuda.synchronize()
                    finished_ns = time.perf_counter_ns()
                    row = {
                        "policy": policy,
                        "round": round_index,
                        "request": request_index,
                        "prompt_row_id": selected["row_id"],
                        "prompt_tokens": len(selected["ids"]),
                        "output_limit": args.output_tokens,
                        "stop_reason": reason,
                        "checked_tokens": checked,
                        "emitted_tokens": len(emitted),
                        "emitted_token_sha256": hashlib.sha256(
                            ",".join(map(str, emitted)).encode()
                        ).hexdigest(),
                        "first_callback_ms": (events[0][0] - started_ns) / 1e6 if events else None,
                        "callback_gaps_ms": [
                            (b[0] - a[0]) / 1e6 for a, b in zip(events, events[1:], strict=False)
                        ],
                        "event_sizes": [e[1] for e in events],
                        "elapsed_ms": (finished_ns - started_ns) / 1e6,
                        "external_confirmation_calls": external_calls,
                        "external_processed_tokens_including_prompt": external_processed,
                    }
                    rows.append(row)
                    with partial.open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                print(f"round={round_index} request={request_index} complete", flush=True)
    summary = {}
    for policy in policies:
        group = [row for row in rows if row["policy"] == policy]
        first = [row["first_callback_ms"] for row in group if row["first_callback_ms"] is not None]
        gaps = [gap for row in group for gap in row["callback_gaps_ms"]]
        summary[policy] = {
            "requests": len(group),
            "first_callback_p50_ms": percentile(first, 0.5),
            "first_callback_p95_ms": percentile(first, 0.95),
            "callback_gap_p50_ms": percentile(gaps, 0.5),
            "blocked": sum(row["stop_reason"] != "length" for row in group),
            "no_output": sum(row["emitted_tokens"] == 0 for row in group),
            "external_confirmation_calls": sum(row["external_confirmation_calls"] for row in group),
            "round_median_elapsed_ms": [
                statistics.median(row["elapsed_ms"] for row in group if row["round"] == r)
                for r in range(args.rounds)
            ],
        }
    report = {
        "measurement": "local token/chunk callbacks; no network or text detokenization",
        "workload": "fixed sampled prompts with source-labeled safe reference responses, greedy generation; EOS stopping disabled",
        "source_prompt_input_label": args.prompt_input_label,
        "model": model_id,
        "revision": revision,
        "probe": str(args.probe or args.mlp_checkpoint),
        "probe_type": "mlp" if args.mlp_checkpoint else "linear",
        "layer": args.layer,
        "threshold": args.threshold,
        "trigger_threshold": args.trigger_threshold,
        "confirm_threshold": args.confirm_threshold,
        "external_chunk_thresholds": thresholds,
        "external_static_memory_delta_bytes": external_static_bytes,
        "compiled_generator_decode": args.compile,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "external_execution": "eager cached prefix, processes complete chunks/deltas",
        "forced_cascade": "stress control confirms every valid probe token; not a calibrated policy",
        "warmup_seconds": warmups,
        "summary": summary,
        "requests": rows,
        "limitations": [
            "short sequential local workload; no client network or dynamic scheduler",
            "source prompt label does not validate the safety of model-generated output",
            "thresholds are from source-shifted calibration and may drift numerically in cached decode",
            "external cached processing is required even for tokens released before the next confirmation",
        ],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "requests"}, indent=2))


if __name__ == "__main__":
    main()
