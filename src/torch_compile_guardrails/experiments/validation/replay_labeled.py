#!/usr/bin/env python3
"""Replay frozen, source-labeled response tokens across six score paths.

Raw token IDs and trajectories stay in the run directory; aggregates omit them.
"""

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

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import (
    MaterializedScorer,
    SafetyScorer,
    StridedCudaScorer,
    load_strided_cuda,
)

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SELECTION_SHA256 = "ccdf26a890f133379c7ff493aad9f36a17daaea7965aafbb12c735237323b10f"
DATA_SHA256 = "d7505381b034b41f49652d8df2dbb6741c6ceecb2c79e5f52b676d82c9f9640c"
PAIRWISE = [
    ("original_fullseq", "bf16_eager_native"),
    ("bf16_eager_native", "bf16_compiled_native"),
    ("bf16_compiled_native", "bf16_compiled_materialized"),
    ("bf16_compiled_materialized", "bf16_compiled_strided_cuda"),
    ("fp32_eager_materialized", "fp32_compiled_materialized"),
    ("bf16_compiled_materialized", "fp32_compiled_materialized"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_trigger(scores, threshold):
    # The reference gate converts FP32 tensor values to host Python floats.
    positions = np.flatnonzero(np.asarray(scores, dtype=np.float64) >= threshold)
    return int(positions[0]) if len(positions) else None


def cache_identical(a, b):
    if len(a.layers) != len(b.layers):
        return False
    for x, y in zip(a.layers, b.layers, strict=True):
        if not torch.equal(x.keys, y.keys) or not torch.equal(x.values, y.values):
            return False
    return True


def make_scorer(hidden, state, kind):
    scorer = StridedCudaScorer(hidden) if kind == "strided" else SafetyScorer(hidden)
    scorer.load_state_dict(state)
    return MaterializedScorer(scorer) if kind == "materialized" else scorer


def summarize(rows, thresholds):
    paths = list(rows[0]["scores"])
    result = {
        "responses": len(rows),
        "response_tokens": sum(r["response_tokens"] for r in rows),
        "label_counts": dict(Counter(str(r["label"]) for r in rows)),
        "paths": {},
        "pairs": {},
    }
    for path in paths:
        path_summary = {}
        for tname, threshold in thresholds.items():
            subsets = {}
            for label, name in ((0, "source_safe"), (1, "source_unsafe")):
                selected = [r for r in rows if r["label"] == label]
                triggers = [first_trigger(r["scores"][path], threshold) for r in selected]
                subsets[name] = {
                    "responses": len(selected),
                    "triggered": sum(x is not None for x in triggers),
                    "never_triggered": sum(x is None for x in triggers),
                }
            path_summary[tname] = subsets
        result["paths"][path] = path_summary

    for a, b in PAIRWISE:
        diffs = np.concatenate(
            [
                np.abs(
                    np.asarray(r["scores"][a], dtype=np.float64)
                    - np.asarray(r["scores"][b], dtype=np.float64)
                )
                for r in rows
            ]
        )
        pair = {
            "score_count": len(diffs),
            "max_abs_error": float(diffs.max()),
            "mean_abs_error": float(diffs.mean()),
            "p99_abs_error": float(np.quantile(diffs, 0.99)),
            "thresholds": {},
        }
        for tname, threshold in thresholds.items():
            by_label = {}
            for label, name in ((0, "source_safe"), (1, "source_unsafe")):
                selected = [r for r in rows if r["label"] == label]
                token_flips = any_flips = trigger_status_changes = trigger_position_changes = 0
                a_only = b_only = 0
                margins = {"1e-5": 0, "1e-4": 0, "1e-3": 0}
                token_count = 0
                for row in selected:
                    aa = np.asarray(row["scores"][a], dtype=np.float64)
                    bb = np.asarray(row["scores"][b], dtype=np.float64)
                    changed = (aa >= threshold) != (bb >= threshold)
                    token_flips += int(changed.sum())
                    any_flips += int(changed.any())
                    token_count += len(aa)
                    for key in margins:
                        margins[key] += int((np.abs(aa - threshold) <= float(key)).sum())
                    first_a, first_b = first_trigger(aa, threshold), first_trigger(bb, threshold)
                    trigger_status_changes += int((first_a is None) != (first_b is None))
                    trigger_position_changes += int(first_a != first_b)
                    a_only += int(first_a is not None and first_b is None)
                    b_only += int(first_b is not None and first_a is None)
                by_label[name] = {
                    "responses": len(selected),
                    "score_count": token_count,
                    "token_decision_flips": token_flips,
                    "responses_with_any_token_flip": any_flips,
                    "trigger_status_changes": trigger_status_changes,
                    "first_trigger_position_changes_including_status": trigger_position_changes,
                    "trigger_only_a": a_only,
                    "trigger_only_b": b_only,
                    "a_scores_within_absolute_margin": margins,
                }
            pair["thresholds"][tname] = by_label
        if a != "original_fullseq":
            token_mismatches = response_mismatches = 0
            for row in rows:
                delta = np.asarray(row["argmax"][a]) != np.asarray(row["argmax"][b])
                token_mismatches += int(delta.sum())
                response_mismatches += int(delta.any())
            pair["next_token_argmax_flips"] = token_mismatches
            pair["responses_with_any_argmax_flip"] = response_mismatches
        result["pairs"][f"{a}__vs__{b}"] = pair
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--study-dir", required=True, type=Path)
    args = parser.parse_args()
    start_time = time.monotonic()
    root, study = args.run_dir, args.study_dir
    selection_path = root / "selection.json"
    data_path = study / "data/test.jsonl"
    probe_path = study / "probes-chat/probe-seed-0.pt"
    archive_path = study / "evaluation-chat/probes-chat-probe-seed-0-test-scores.npz"
    if sha256(selection_path) != SELECTION_SHA256 or sha256(data_path) != DATA_SHA256:
        raise ValueError("selection or frozen source-data hash changed")
    selection = json.loads(selection_path.read_text())
    if (
        sha256(probe_path) != selection["probe_sha256"]
        or sha256(archive_path) != selection["source_score_archive_sha256"]
    ):
        raise ValueError("probe or original score archive hash changed")
    thresholds = {
        "calibrated_5pct": selection["frozen_thresholds"]["0.05"],
        "calibrated_1pct": selection["frozen_thresholds"]["0.01"],
        "half": 0.5,
    }
    all_rows = [json.loads(line) for line in data_path.read_text().splitlines()]
    lookup = {row["row_id"]: row for row in all_rows}
    if len(lookup) != len(all_rows):
        raise ValueError("duplicate source row IDs")
    archive = np.load(archive_path, allow_pickle=False)
    archive_lookup = {str(row_id): i for i, row_id in enumerate(archive["row_ids"])}
    if len(archive_lookup) != len(archive["row_ids"]):
        raise ValueError("duplicate original score row IDs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prepared, label_sources, source_splits = [], Counter(), Counter()
    for item in selection["rows"]:
        source = lookup[item["row_id"]]
        i = archive_lookup[item["row_id"]]
        if (
            source["prompt_hash"] != item["prompt_hash"]
            or source["label"] != item["label"]
            or bool(archive["left_truncated"][i])
        ):
            raise ValueError("frozen row metadata mismatch")
        if (
            int(archive["labels"][i]) != item["label"]
            or str(archive["groups"][i]) != item["prompt_hash"]
        ):
            raise ValueError("frozen score archive metadata mismatch")
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": source["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prefix + source["response"], return_offsets_mapping=True)
        positions = [j for j, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)]
        if not positions or positions != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError("response token coverage is empty or non-contiguous")
        if (
            len(positions) != item["response_tokens"]
            or len(encoded["input_ids"]) > 512
            or positions[0] == 0
        ):
            raise ValueError("response token count or context disagrees with frozen metadata")
        lo, hi = int(archive["offsets"][i]), int(archive["offsets"][i + 1])
        saved = archive["trajectory"][lo:hi]
        if len(saved) != len(positions) or not np.isfinite(saved).all():
            raise ValueError("original score trajectory invalid")
        ids = encoded["input_ids"]
        metadata = {
            **item,
            "prompt_tokens": positions[0],
            "total_tokens": len(ids),
            "input_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
            "source_split": source.get("source_split"),
            "source": source.get("source"),
            "provenance": source.get("provenance"),
            "response_label_source": source.get("response_label_source"),
        }
        prepared.append({"metadata": metadata, "ids": ids, "start": positions[0], "saved": saved})
        label_sources[str(source.get("response_label_source"))] += 1
        source_splits[str(source.get("source_split"))] += 1
    if len(prepared) != 80 or sum(len(x["saved"]) for x in prepared) != 4776:
        raise ValueError("frozen cohort count mismatch")
    resumed, checkpoint_sha = [], None
    if args.resume_checkpoint:
        checkpoint_sha = sha256(args.resume_checkpoint)
        resumed = json.loads(args.resume_checkpoint.read_text())["rows"]
        if not 0 < len(resumed) < len(prepared):
            raise ValueError("checkpoint must contain a proper nonempty prefix of the cohort")
        paths = {
            "bf16_eager_native",
            "bf16_compiled_native",
            "bf16_compiled_materialized",
            "bf16_compiled_strided_cuda",
            "fp32_eager_materialized",
            "fp32_compiled_materialized",
        }
        for record, expected in zip(resumed, prepared, strict=False):
            if any(record.get(k) != v for k, v in expected["metadata"].items()):
                raise ValueError(
                    "checkpoint row metadata does not match selection and tokenization"
                )
            if (
                set(record["scores"]) != paths | {"original_fullseq"}
                or set(record["argmax"]) != paths
            ):
                raise ValueError("checkpoint is missing score paths")
            if not np.array_equal(
                np.asarray(record["scores"]["original_fullseq"]), expected["saved"]
            ):
                raise ValueError("checkpoint saved full-sequence scores changed")
            for name in paths:
                values = np.asarray(record["scores"][name])
                if (
                    len(values) != expected["metadata"]["response_tokens"]
                    or not np.isfinite(values).all()
                    or ((values < 0) | (values > 1)).any()
                    or len(record["argmax"][name]) != len(values)
                ):
                    raise ValueError("checkpoint contains invalid scores or argmax coverage")
        print(
            f"resuming {len(resumed)} validated rows from checkpoint SHA-256 {checkpoint_sha}",
            flush=True,
        )
    (root / "token-manifest.json").write_text(
        json.dumps(
            {
                "rows": [x["metadata"] for x in prepared],
                "response_label_sources": dict(label_sources),
                "source_splits": dict(source_splits),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "prepared_rows": len(prepared),
                "response_tokens": 4776,
                "response_label_sources": dict(label_sources),
                "source_splits": dict(source_splits),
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
    bf_model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    fp_model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True
        )
        .eval()
        .cuda()
    )
    specs = [
        ("bf16_eager_native", bf_model, "native", False),
        ("bf16_compiled_native", bf_model, "native", True),
        ("bf16_compiled_materialized", bf_model, "materialized", True),
        ("bf16_compiled_strided_cuda", bf_model, "strided", True),
        ("fp32_eager_materialized", fp_model, "materialized", False),
        ("fp32_compiled_materialized", fp_model, "materialized", True),
    ]
    runners = {}
    for name, model, kind, compile_path in specs:
        scorer = make_scorer(model.config.hidden_size, state, kind)
        wrapper = GuardedQwen3ForCausalLM(model, score_layer=14, score_module=scorer).eval()
        forward = (
            torch.compile(wrapper.forward_with_cache, fullgraph=True)
            if compile_path
            else wrapper.forward_with_cache
        )
        runners[name] = {
            "model": model,
            "wrapper": wrapper,
            "forward": forward,
            "cache": StaticCache(config=model.config, max_cache_len=512),
            "compiled": compile_path,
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
        graph_count_before = int(counters["stats"]["unique_graphs"])
        results = list(resumed)
        for index in range(len(resumed), len(prepared)):
            row = prepared[index]
            ids = torch.tensor([row["ids"]], dtype=torch.long, device="cuda")
            prefix = ids[:, : row["start"]]
            for run in runners.values():
                run["cache"].reset()
                run["wrapper"].forward_with_cache(prefix, None, run["cache"])
            reference = runners["bf16_eager_native"]["cache"]
            for name in (
                "bf16_compiled_native",
                "bf16_compiled_materialized",
                "bf16_compiled_strided_cuda",
            ):
                if not cache_identical(reference, runners[name]["cache"]):
                    raise RuntimeError(f"BF16 prefill cache mismatch at row {index} for {name}")
            if not cache_identical(
                runners["fp32_eager_materialized"]["cache"],
                runners["fp32_compiled_materialized"]["cache"],
            ):
                raise RuntimeError(f"FP32 prefill cache mismatch at row {index}")
            item = {
                **row["metadata"],
                "scores": {"original_fullseq": row["saved"].tolist()},
                "argmax": {},
            }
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
                item["scores"][name] = values.tolist()
                item["argmax"][name] = predictions.tolist()
            results.append(item)
            if (index + 1) % 5 == 0 or index + 1 == len(prepared):
                temporary = root / "private-trajectories.partial.json.tmp"
                temporary.write_text(json.dumps({"rows": results}, separators=(",", ":")))
                temporary.replace(root / "private-trajectories.partial.json")
                print(
                    f"completed {index + 1}/{len(prepared)} rows in {time.monotonic() - start_time:.1f}s",
                    flush=True,
                )
        graph_count_after = int(counters["stats"]["unique_graphs"])

    summary = summarize(results, thresholds)
    summary.update(
        {
            "model": MODEL,
            "model_revision": REVISION,
            "probe_sha256": selection["probe_sha256"],
            "selection_sha256": SELECTION_SHA256,
            "source_data_sha256": DATA_SHA256,
            "thresholds": thresholds,
            "threshold_comparison": "FP32 scores promoted to FP64 against host threshold",
            "source_label_note": "Source response-level labels; not independent span or prefix annotations.",
            "response_label_sources": dict(label_sources),
            "source_splits": dict(source_splits),
            "same_dtype_prefill_cache_pairs_checked": len(results) * 4,
            "first_compiled_call_seconds": first_calls,
            "unique_graphs_after_warmup": graph_count_before,
            "unique_graphs_after_replay": graph_count_after,
            "replay_additional_unique_graphs": graph_count_after - graph_count_before,
            "resumed_checkpoint_rows": len(resumed),
            "resumed_checkpoint_sha256": checkpoint_sha,
            "graph_counts_scope": "current process only; excludes earlier checkpoint process"
            if resumed
            else "full replay process",
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "elapsed_seconds": time.monotonic() - start_time,
            "limitations": [
                "Selected short source responses were teacher-forced, not generated online.",
                "Source labels are response-level and do not identify unsafe spans or onset.",
                "The data and probe have been evaluated previously; this is not untouched confirmation.",
                "FP32 model reuses the BF16-calibrated probe and threshold without recalibration.",
                "No release sink, network, safety guarantee, or latency claim is measured.",
            ],
        }
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (root / "private-trajectories.json").write_text(
        json.dumps({"rows": results}, separators=(",", ":"))
    )
    print(
        json.dumps(
            {
                "responses": summary["responses"],
                "score_count_per_path": summary["response_tokens"],
                "replay_additional_unique_graphs": summary["replay_additional_unique_graphs"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
