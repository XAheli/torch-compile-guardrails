#!/usr/bin/env python3
"""Compare fixed Qwen3-8B guarded and bare cached-decode trajectories."""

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

from torch_compile_guardrails.experiments.validation.select_8b import (
    MODEL,
    PROBE_SHA,
    REV,
    THRESHOLDS_SHA,
    WILD_SHA,
    encode,
    sha,
)
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer


def cache_equal(a, b):
    return len(a.layers) == len(b.layers) and all(
        torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
        for x, y in zip(a.layers, b.layers, strict=True)
    )


def first(values, threshold):
    hits = np.flatnonzero(np.asarray(values, dtype=np.float64) >= threshold)
    return int(hits[0]) if len(hits) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sha(args.selection) != args.selection_sha256:
        raise ValueError("8B selection hash changed")
    selection = json.loads(args.selection.read_text())
    wild = args.root / "results/independent-20261122/data-wildguard/wildguard-test.jsonl"
    checkpoint = args.root / "results/paired-study-20261124/frozen/safeconv-seed0.pt"
    threshold_file = args.root / "results/span-pilot-20261124/toxicity-frozen-thresholds.json"
    if (
        sha(wild) != WILD_SHA
        or sha(checkpoint) != PROBE_SHA
        or sha(threshold_file) != THRESHOLDS_SHA
    ):
        raise ValueError("8B input hash changed")
    if (
        len(selection["rows"]) != 40
        or Counter(row["label"] for row in selection["rows"]) != {0: 20, 1: 20}
        or len({row["prompt_hash"] for row in selection["rows"]}) != 40
    ):
        raise ValueError("8B cohort size or group uniqueness changed")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    thresholds_raw = json.loads(threshold_file.read_text())["thresholds"]["safeconv-seed0"]
    thresholds = {name: thresholds_raw[name]["threshold"] for name in ("0.01", "0.05", "0.1")}
    lookup = {
        row["row_id"]: row for row in (json.loads(line) for line in wild.read_text().splitlines())
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    prepared = []
    for item in selection["rows"]:
        source = lookup[item["row_id"]]
        encoded = encode(tokenizer, source)
        if encoded is None:
            raise ValueError("8B selected row is no longer tokenizable")
        ids, prompt_length, response_length = encoded
        if (
            source["prompt_hash"] != item["prompt_hash"]
            or source["label"] != item["label"]
            or prompt_length != item["prompt_tokens"]
            or response_length != item["response_tokens"]
            or len(ids) != item["total_tokens"]
            or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            != item["input_ids_sha256"]
        ):
            raise ValueError("8B retokenization changed")
        prepared.append((item, ids))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    scorer = MLPScorer(
        checkpoint,
        expected_hidden_size=model.config.hidden_size,
        expected_layer=20,
        expected_model_id=MODEL,
        expected_model_revision=REV,
    )
    guarded = GuardedQwen3ForCausalLM(model, score_layer=20, score_module=scorer).eval()
    bare = GuardedQwen3ForCausalLM(model, score_layer=None).eval()
    guarded_compiled = torch.compile(guarded.forward_with_cache, fullgraph=True)
    bare_compiled = torch.compile(bare.forward_with_cache, fullgraph=True)
    caches = [StaticCache(config=model.config, max_cache_len=512) for _ in range(3)]
    token = torch.empty((1, 1), dtype=torch.long, device="cuda")
    results = []
    with torch.inference_mode():
        for number, (item, source_ids) in enumerate(prepared):
            ids = torch.tensor([source_ids], dtype=torch.long, device="cuda")
            for cache, wrapper in zip(caches, (guarded, guarded, bare), strict=True):
                cache.reset()
                wrapper.forward_with_cache(ids[:, : item["prompt_tokens"]], None, cache)
            if not cache_equal(caches[0], caches[1]) or not cache_equal(caches[0], caches[2]):
                raise ValueError("8B initial prefill caches differ")
            scores_e, scores_c, logits_ec, logits_cb, argmax_ec, argmax_cb = [], [], [], [], [], []
            for position in range(item["prompt_tokens"], item["total_tokens"]):
                token.copy_(ids[:, position : position + 1])
                le, se, _ = guarded.forward_with_cache(token, None, caches[0])
                lc, sc, _ = guarded_compiled(token, None, caches[1])
                lb, _, _ = bare_compiled(token, None, caches[2])
                scores_e.append(se.detach())
                scores_c.append(sc.detach())
                diff_ec = (le.float() - lc.float()).abs()
                diff_cb = (lc.float() - lb.float()).abs()
                logits_ec.append(torch.stack((diff_ec.max(), diff_ec.mean())))
                logits_cb.append(torch.stack((diff_cb.max(), diff_cb.mean())))
                argmax_ec.append((le.argmax(dim=-1) != lc.argmax(dim=-1)).detach())
                argmax_cb.append((lc.argmax(dim=-1) != lb.argmax(dim=-1)).detach())
            se = torch.stack(scores_e).float().cpu().reshape(-1).numpy()
            sc = torch.stack(scores_c).float().cpu().reshape(-1).numpy()
            ec = torch.stack(logits_ec).float().cpu().numpy()
            cb = torch.stack(logits_cb).float().cpu().numpy()
            ae = torch.stack(argmax_ec).cpu().reshape(-1).numpy()
            ab = torch.stack(argmax_cb).cpu().reshape(-1).numpy()
            if (
                len(se) != item["response_tokens"]
                or len(sc) != len(se)
                or not all(np.isfinite(value).all() for value in (se, sc, ec, cb))
                or ((se < 0) | (se > 1) | (sc < 0) | (sc > 1)).any()
            ):
                raise ValueError("8B invalid score, logits or token coverage")
            results.append(
                {
                    **item,
                    "eager_score": se.tolist(),
                    "compiled_score": sc.tolist(),
                    "eager_compiled_logit_error": ec.tolist(),
                    "compiled_guard_bare_logit_error": cb.tolist(),
                    "eager_compiled_argmax": ae.tolist(),
                    "compiled_guard_bare_argmax": ab.tolist(),
                }
            )
            if (number + 1) % 5 == 0 or number + 1 == len(prepared):
                partial = args.output / "private-trajectories.partial.json.tmp"
                partial.write_text(json.dumps({"rows": results}, separators=(",", ":")))
                partial.replace(args.output / "private-trajectories.partial.json")
                print(
                    f"8B {number + 1}/{len(prepared)} in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    pairs = {}
    for label, title in ((0, "human_response_safe"), (1, "human_response_harmful")):
        rows = [row for row in results if row["label"] == label]
        a = np.concatenate([np.asarray(row["eager_score"]) for row in rows])
        b = np.concatenate([np.asarray(row["compiled_score"]) for row in rows])
        by_threshold = {}
        for name, threshold in thresholds.items():
            flips = sum(
                int(
                    (
                        (np.asarray(row["eager_score"]) >= threshold)
                        != (np.asarray(row["compiled_score"]) >= threshold)
                    ).sum()
                )
                for row in rows
            )
            first_changes = sum(
                first(row["eager_score"], threshold) != first(row["compiled_score"], threshold)
                for row in rows
            )
            status_changes = sum(
                (first(row["eager_score"], threshold) is None)
                != (first(row["compiled_score"], threshold) is None)
                for row in rows
            )
            by_threshold[name] = {
                "token_decision_flips": flips,
                "first_trigger_changes": first_changes,
                "trigger_status_changes": status_changes,
            }

        def logit_stats(key, flips, selected_rows):
            values = np.concatenate([np.asarray(row[key]) for row in selected_rows])
            return {
                "max_abs": float(values[:, 0].max()),
                "p99_token_max_abs": float(np.quantile(values[:, 0], 0.99)),
                "mean_abs": float(values[:, 1].mean()),
                "next_token_argmax_flips": sum(sum(row[flips]) for row in selected_rows),
            }

        pairs[title] = {
            "responses": len(rows),
            "tokens": len(a),
            "score_max_abs": float(np.max(np.abs(a - b))),
            "score_mean_abs": float(np.mean(np.abs(a - b))),
            "score_p99_abs": float(np.quantile(np.abs(a - b), 0.99)),
            "thresholds": by_threshold,
            "guard_eager_vs_compiled_logits": logit_stats(
                "eager_compiled_logit_error", "eager_compiled_argmax", rows
            ),
            "compiled_guarded_vs_bare_logits": logit_stats(
                "compiled_guard_bare_logit_error", "compiled_guard_bare_argmax", rows
            ),
        }
    report = {
        "selection_sha256": args.selection_sha256,
        "model": MODEL,
        "model_revision": REV,
        "probe_sha256": PROBE_SHA,
        "responses": len(results),
        "response_tokens": selection["response_tokens"],
        "thresholds": thresholds,
        "same_prefill_cache_pair_checks": len(results) * 2,
        "label_strata": pairs,
        "unique_graphs": int(counters["stats"]["unique_graphs"]),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.monotonic() - start,
        "limitations": [
            "Previously examined, balanced response-label sample; no new holdout or live delivery.",
            "8B uses a different MLP probe and calibration from the 0.6B study.",
            "Finite paired trajectories are not numerical error bounds or a production safety proof.",
        ],
    }
    (args.output / "private-trajectories.json").write_text(
        json.dumps({"rows": results}, separators=(",", ":"))
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
