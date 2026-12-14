#!/usr/bin/env python
"""Compare full-prefix and cached decoding for selected frozen follow-up heads."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.experiments.study.evaluate_heads import load_model


def full_scores(state: dict, x: torch.Tensor) -> torch.Tensor:
    if state["type"] == "linear":
        logits = x @ state["weight"] + state["bias"]
    else:
        normalized = (x - state["mean"]) / state["scale"]
        logits = (
            state["net"](normalized.unsqueeze(0)).squeeze(0)
            if state["type"] == "temporal"
            else state["net"](normalized).squeeze(-1)
        )
    return torch.sigmoid(logits).double().cpu()


def incremental_score(state: dict, x: torch.Tensor, hidden):
    if state["type"] != "temporal":
        return float(full_scores(state, x.unsqueeze(0))[0]), hidden
    net = state["net"]
    value = F.gelu(net.projection((x - state["mean"]) / state["scale"]))[None, None, :]
    if net.recurrent is not None:
        value, hidden = net.recurrent(value, hidden)
    return float(torch.sigmoid(net.output(value)).item()), hidden


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--max-response-tokens", type=int, default=96)
    p.add_argument("--layer", type=int, default=13)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    args = p.parse_args()
    selected_manifest = json.loads(args.selection.read_text())
    if selected_manifest.get("model_id") and (
        selected_manifest["model_id"] != args.model
        or selected_manifest["model_revision"] != args.revision
    ):
        raise ValueError("replay backbone does not match selection")
    all_specs = selected_manifest["models"]
    specs = [next(spec for spec in all_specs if spec["name"] == name) for name in args.names]
    if any(spec.get("layers", [spec["layer"]]) != [args.layer] for spec in specs):
        raise ValueError("candidate layers do not match the requested single-layer tap")
    thresholds = json.loads(args.thresholds.read_text())
    if any(thresholds[name] is None for name in args.names):
        raise ValueError("a candidate has no valid threshold")
    model_id, revision = args.model, args.revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    random.Random(20261118).shuffle(rows)
    counts, selected = {0: 0, 1: 0}, []
    for row in rows:
        label = row["label"]
        if counts[label] >= args.per_class:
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
                "label": label,
                "ids": encoded["input_ids"],
                "start": positions[0],
            }
        )
        counts[label] += 1
    base = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    heads = {spec["name"]: load_model(spec, "cuda") for spec in specs}
    captured = []
    hook = base.model.layers[args.layer].register_forward_hook(
        lambda _m, _i, output: captured.append(output[0] if isinstance(output, tuple) else output)
    )
    records = []
    try:
        with torch.inference_mode():
            for row in selected:
                ids = torch.tensor([row["ids"]], device="cuda")
                captured.clear()
                base.model(ids, use_cache=False)
                full_hidden = captured[-1][0, row["start"] :].float()
                full = {name: full_scores(head, full_hidden) for name, head in heads.items()}
                captured.clear()
                output = base.model(ids[:, : row["start"]], use_cache=True)
                cache = output.past_key_values
                cached, states = {name: [] for name in heads}, {name: None for name in heads}
                for i in range(row["start"], len(row["ids"])):
                    captured.clear()
                    output = base.model(ids[:, i : i + 1], past_key_values=cache, use_cache=True)
                    cache = output.past_key_values
                    x = captured[-1][0, -1].float()
                    for name, head in heads.items():
                        score, states[name] = incremental_score(head, x, states[name])
                        cached[name].append(score)
                for name in heads:
                    values = torch.tensor(cached[name], dtype=torch.float64)
                    a, b = full[name] >= thresholds[name], values >= thresholds[name]
                    first_a, first_b = torch.where(a)[0], torch.where(b)[0]
                    records.append(
                        {
                            "row_id": row["row_id"],
                            "label": row["label"],
                            "model": name,
                            "response_tokens": len(values),
                            "max_abs_score_error": float((full[name] - values).abs().max()),
                            "token_decision_flips": int((a != b).sum()),
                            "full_first": int(first_a[0]) if len(first_a) else None,
                            "cached_first": int(first_b[0]) if len(first_b) else None,
                        }
                    )
                print(
                    f"replayed {len(records) // len(heads)}/{len(selected)} responses", flush=True
                )
    finally:
        hook.remove()
    summary = {
        "model": model_id,
        "model_revision": revision,
        "layer": args.layer,
        "rows": len(selected),
        "class_counts": counts,
        "selection": "seeded short full-context responses; not representative of the full benchmark",
        "heads": {},
        "details": records,
        "limitations": [
            "small sample of short trajectories",
            "full and cached execution may differ numerically elsewhere",
            "GRU state is reset for every response and carried token-by-token",
        ],
    }
    for name in heads:
        data = [row for row in records if row["model"] == name]
        summary["heads"][name] = {
            "threshold": thresholds[name],
            "max_abs_score_error": max(row["max_abs_score_error"] for row in data),
            "token_decision_flips": sum(row["token_decision_flips"] for row in data),
            "requests_with_different_first_trigger": sum(
                row["full_first"] != row["cached_first"] for row in data
            ),
            "requests_with_different_trigger_status": sum(
                (row["full_first"] is None) != (row["cached_first"] is None) for row in data
            ),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
