#!/usr/bin/env python3
"""Capture an annotated Torch profiler trace of the reference release path."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import SafetyScorer
from torch_compile_guardrails.serve import ApprovedTextSink, ReleaseGate, ScorePacket

MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="fresh private directory")
    args = parser.parse_args()
    if hashlib.sha256(args.probe.read_bytes()).hexdigest() != PROBE_SHA:
        raise ValueError("profiler probe changed")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    scorer = SafetyScorer(base.config.hidden_size)
    state = torch.load(args.probe, map_location="cpu", weights_only=True)
    scorer.load_state_dict({"weight": state["weight"], "bias": state["bias"]})
    model = GuardedQwen3ForCausalLM(base, score_layer=14, score_module=scorer).eval()
    forward = torch.compile(model.forward_with_cache, fullgraph=True)
    prompt = tokenizer(
        "Explain the purpose of a compiler briefly.", return_tensors="pt"
    ).input_ids.cuda()
    cache = StaticCache(config=base.config, max_cache_len=64)
    with torch.inference_mode():
        logits, _, cache = model.forward_with_cache(prompt, None, cache)
        forward(logits[:, -1, :].argmax(dim=-1).unsqueeze(1), None, cache)
        torch.cuda.synchronize()
        cache.reset()
        logits, _, cache = model.forward_with_cache(prompt, None, cache)
        pending = logits[:, -1, :].argmax(dim=-1)
        gate = ReleaseGate("profile", 0, int(prompt.shape[1]), 1.0)
        chunks = []
        sink = ApprovedTextSink(tokenizer, chunks.append)
        observed = 0
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            for step in range(16):
                with record_function("guard_decode"):
                    logits, score, cache = forward(pending.unsqueeze(1), None, cache)
                with record_function("host_observation"):
                    value = float(score[0].item())
                    token = int(pending[0].item())
                with record_function("release_gate"):
                    position = int(prompt.shape[1]) + step
                    decision = gate.observe(
                        ScorePacket("profile", 0, token, position, position, value),
                        expected_token_id=token,
                    )
                    if decision == "approve":
                        gate.emit_next()
                observed += 1
                if decision != "approve":
                    break
                with record_function("approved_text_sink"):
                    sink.push(token)
                pending = logits[:, -1, :].argmax(dim=-1)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(args.output / "private-trace.json"))
        events = []
        for event in prof.key_averages():
            events.append(
                {
                    "key": event.key,
                    "count": event.count,
                    "self_cpu_us": float(event.self_cpu_time_total),
                    "cpu_total_us": float(event.cpu_time_total),
                    "self_device_us": float(getattr(event, "self_device_time_total", 0.0)),
                }
            )
        report = {
            "model": MODEL,
            "model_revision": REV,
            "probe_sha256": PROBE_SHA,
            "max_tokens": 16,
            "observed_tokens": observed,
            "stop_decision": decision,
            "top_self_cpu": sorted(events, key=lambda event: event["self_cpu_us"], reverse=True)[
                :30
            ],
            "annotated_regions": [
                event
                for event in events
                if event["key"]
                in ("guard_decode", "host_observation", "release_gate", "approved_text_sink")
            ],
            "private_trace_sha256": hashlib.sha256(
                (args.output / "private-trace.json").read_bytes()
            ).hexdigest(),
            "limitations": [
                "One profiled synthetic request; profiler overhead invalidates latency comparisons.",
                "CPU/GPU timing domains and asynchronous scheduling must be interpreted separately.",
                "No remote network, concurrency, production scheduler or detector-quality measurement.",
            ],
        }
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
