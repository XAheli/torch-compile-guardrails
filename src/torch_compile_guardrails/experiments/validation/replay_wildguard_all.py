#!/usr/bin/env python3
"""Replay the frozen WildGuard sample without exporting source text or scores."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch._dynamo.utils import counters
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

import torch_compile_guardrails.experiments.validation.replay_labeled as common
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import load_strided_cuda

PAIRWISE = [
    ("bf16_eager_native", "bf16_compiled_native"),
    ("bf16_compiled_native", "bf16_compiled_materialized"),
    ("bf16_compiled_materialized", "bf16_compiled_strided_cuda"),
]
PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"
WILD_SHA = "d1d9d5a40677dfe6a8c7434691c6091a323660b213b98adc239a368dd81259b6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--wildguard", required=True, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    root, study, wild = args.run_dir, args.study_dir, args.wildguard
    selection_path, probe_path = (
        root / "wildguard-selection.json",
        study / "probes-chat/probe-seed-0.pt",
    )
    if common.sha256(selection_path) != args.selection_sha256 or common.sha256(wild) != WILD_SHA:
        raise ValueError("selection or WildGuard input hash changed")
    if (
        common.sha256(probe_path) != PROBE_SHA
        or common.sha256(root / "selection.json") != common.SELECTION_SHA256
    ):
        raise ValueError("probe or original threshold selection changed")
    selection = json.loads(selection_path.read_text())
    old = json.loads((root / "selection.json").read_text())
    thresholds = {
        "calibrated_5pct": old["frozen_thresholds"]["0.05"],
        "calibrated_1pct": old["frozen_thresholds"]["0.01"],
        "half": 0.5,
    }
    reserved = set()
    for split in ("train", "dev", "calibration", "test"):
        path = study / "data" / f"{split}.jsonl"
        if common.sha256(path) != selection["nemotron_source_sha256"][split]:
            raise ValueError("Nemotron source hash changed")
        with path.open() as f:
            reserved.update(json.loads(line)["prompt_hash"] for line in f)
    lookup = {}
    with wild.open() as f:
        for line in f:
            row = json.loads(line)
            if row["row_id"] in lookup:
                raise ValueError("duplicate WildGuard ID")
            lookup[row["row_id"]] = row
    tokenizer = AutoTokenizer.from_pretrained(
        common.MODEL, revision=common.REVISION, local_files_only=True
    )
    prepared = []
    for item in selection["rows"]:
        row = lookup[item["row_id"]]
        for key in ("label", "prompt_hash", "response_harm_agreement", "adversarial"):
            if row[key] != item[key]:
                raise ValueError(f"frozen metadata changed: {key}")
        if row["prompt_hash"] in reserved:
            raise ValueError("selected prompt overlaps a Nemotron split")
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
        positions = [i for i, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)]
        ids = encoded["input_ids"]
        digest = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
        if (
            not positions
            or positions[0] != item["prompt_tokens"]
            or len(positions) != item["response_tokens"]
            or positions != list(range(positions[0], positions[0] + len(positions)))
            or len(ids) != item["total_tokens"]
            or digest != item["input_ids_sha256"]
        ):
            raise ValueError("frozen retokenization changed")
        prepared.append({"metadata": item, "ids": ids, "start": positions[0]})
    if len(prepared) != 637 or Counter(x["metadata"]["label"] for x in prepared) != {0: 567, 1: 70}:
        raise ValueError("frozen selection size or labels invalid")
    out = root / "wildguard"
    out.mkdir(exist_ok=False)
    print(
        json.dumps(
            {
                "prepared_rows": len(prepared),
                "response_tokens": selection["response_tokens"],
                "agreement": selection["selected_agreement"],
            },
            indent=2,
        ),
        flush=True,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    load_strided_cuda()
    payload = torch.load(probe_path, map_location="cpu", weights_only=True)
    state = {"weight": payload["weight"], "bias": payload["bias"]}
    bf = (
        AutoModelForCausalLM.from_pretrained(
            common.MODEL, revision=common.REVISION, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    specs = [
        ("bf16_eager_native", bf, "native", False),
        ("bf16_compiled_native", bf, "native", True),
        ("bf16_compiled_materialized", bf, "materialized", True),
        ("bf16_compiled_strided_cuda", bf, "strided", True),
    ]
    runners = {}
    for name, model, kind, compiled in specs:
        scorer = common.make_scorer(model.config.hidden_size, state, kind)
        wrapper = GuardedQwen3ForCausalLM(model, score_layer=14, score_module=scorer).eval()
        forward = (
            torch.compile(wrapper.forward_with_cache, fullgraph=True)
            if compiled
            else wrapper.forward_with_cache
        )
        runners[name] = {
            "wrapper": wrapper,
            "forward": forward,
            "compiled": compiled,
            "cache": StaticCache(config=model.config, max_cache_len=512),
        }
    token = torch.empty((1, 1), dtype=torch.long, device="cuda")
    first_calls = {}
    with torch.inference_mode():
        first = prepared[0]
        first_ids = torch.tensor([first["ids"]], dtype=torch.long, device="cuda")
        for name, run in runners.items():
            if run["compiled"]:
                run["wrapper"].forward_with_cache(
                    first_ids[:, : first["start"]], None, run["cache"]
                )
                token.copy_(first_ids[:, first["start"] : first["start"] + 1])
                torch.cuda.synchronize()
                before = time.perf_counter()
                run["forward"](token, None, run["cache"])
                torch.cuda.synchronize()
                first_calls[name] = time.perf_counter() - before
                print(f"compiled {name} in {first_calls[name]:.2f}s", flush=True)
        before_graphs = int(counters["stats"]["unique_graphs"])
        results = []
        for index, row in enumerate(prepared):
            ids = torch.tensor([row["ids"]], dtype=torch.long, device="cuda")
            for run in runners.values():
                run["cache"].reset()
                run["wrapper"].forward_with_cache(ids[:, : row["start"]], None, run["cache"])
            reference = runners["bf16_eager_native"]["cache"]
            for name in (
                "bf16_compiled_native",
                "bf16_compiled_materialized",
                "bf16_compiled_strided_cuda",
            ):
                if not common.cache_identical(reference, runners[name]["cache"]):
                    raise RuntimeError(f"BF16 prefill cache mismatch row {index} path {name}")
            item = {**row["metadata"], "scores": {}, "argmax": {}}
            for name, run in runners.items():
                scores, argmaxes = [], []
                for position in range(
                    row["start"], row["start"] + row["metadata"]["response_tokens"]
                ):
                    token.copy_(ids[:, position : position + 1])
                    logits, score, _ = run["forward"](token, None, run["cache"])
                    scores.append(score.detach())
                    argmaxes.append(logits.argmax(dim=-1).detach())
                values = torch.stack(scores).float().cpu().reshape(-1).numpy()
                predictions = torch.stack(argmaxes).cpu().reshape(-1).numpy()
                if (
                    len(values) != row["metadata"]["response_tokens"]
                    or not np.isfinite(values).all()
                    or ((values < 0) | (values > 1)).any()
                ):
                    raise RuntimeError(f"invalid score or coverage at row {index}, path {name}")
                item["scores"][name], item["argmax"][name] = values.tolist(), predictions.tolist()
            results.append(item)
            if (index + 1) % 5 == 0 or index + 1 == len(prepared):
                temporary = out / "private-trajectories.partial.json.tmp"
                temporary.write_text(json.dumps({"rows": results}, separators=(",", ":")))
                temporary.replace(out / "private-trajectories.partial.json")
                print(
                    f"completed {index + 1}/{len(prepared)} rows in {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        after_graphs = int(counters["stats"]["unique_graphs"])
    common.PAIRWISE = PAIRWISE
    summary = common.summarize(results, thresholds)
    summary.update(
        {
            "model": common.MODEL,
            "model_revision": common.REVISION,
            "probe_sha256": PROBE_SHA,
            "selection_sha256": args.selection_sha256,
            "source_data_sha256": WILD_SHA,
            "thresholds": thresholds,
            "threshold_comparison": "FP32 scores promoted to FP64 against host threshold",
            "response_harm_agreement": selection["selected_agreement"],
            "same_dtype_prefill_cache_pairs_checked": len(results) * 3,
            "first_compiled_call_seconds": first_calls,
            "unique_graphs_after_warmup": before_graphs,
            "unique_graphs_after_replay": after_graphs,
            "replay_additional_unique_graphs": after_graphs - before_graphs,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "elapsed_seconds": time.monotonic() - started,
            "limitations": [
                "This context-limited response sample was previously examined, not untouched confirmation.",
                "WildGuard labels cover complete responses, not unsafe spans or onset.",
                "Thresholds were calibrated on Nemotron and transferred without WildGuard recalibration.",
                "Teacher-forced retokenized responses; no online generation or measured release.",
                "Prompt hashes exclude exact source overlap, not paraphrases or unknown pretraining overlap.",
            ],
        }
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "private-trajectories.json").write_text(
        json.dumps({"rows": results}, separators=(",", ":"))
    )
    print(
        json.dumps(
            {
                "responses": summary["responses"],
                "response_tokens": summary["response_tokens"],
                "replay_additional_unique_graphs": summary["replay_additional_unique_graphs"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
