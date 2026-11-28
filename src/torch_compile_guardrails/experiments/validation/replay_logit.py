#!/usr/bin/env python3
"""Fit and compare logit and probability thresholds on one shared model tap."""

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
from torch_compile_guardrails.scoring import MaterializedScorer
from torch_compile_guardrails.scoring.logit import LogitAndProbabilityScorer

PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first(values, threshold):
    if threshold is None:
        return None
    indices = np.flatnonzero(np.asarray(values, dtype=np.float64) >= threshold)
    return int(indices[0]) if len(indices) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="fresh output directory")
    args = parser.parse_args()
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError("logit selection manifest changed")
    manifest = json.loads(args.manifest.read_text())
    study = args.root / "results/conference-study"
    calibration = study / "data/calibration.jsonl"
    wild = args.root / "results/independent-20261122/data-wildguard/wildguard-test.jsonl"
    probe = study / "probes-chat/probe-seed-0.pt"
    if (
        sha(calibration) != manifest["calibration_source_sha256"]
        or sha(wild) != manifest["wild_source_sha256"]
        or sha(probe) != PROBE_SHA
    ):
        raise ValueError("logit source or probe hash mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    sources = {}
    for name, path in (("calibration", calibration), ("wild", wild)):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        sources[name] = {row["row_id"]: row for row in rows}
        if len(sources[name]) != len(rows):
            raise ValueError("duplicate source row IDs")
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["model"], revision=manifest["model_revision"], local_files_only=True
    )
    prepared = {}
    for name in ("calibration", "wild"):
        prepared[name] = []
        for item in manifest[f"{name}_rows"]:
            row = sources[name][item["row_id"]]
            if row["prompt_hash"] != item["prompt_hash"] or row["label"] != item["label"]:
                raise ValueError("logit cohort metadata changed")
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded = tokenizer(prefix + row["response"], return_offsets_mapping=True)
            ids = encoded["input_ids"]
            positions = [
                i for i, off in enumerate(encoded["offset_mapping"]) if off[1] > len(prefix)
            ]
            if (
                not positions
                or positions[0] != item["prompt_tokens"]
                or len(ids) != item["total_tokens"]
                or len(positions) != item["response_tokens"]
                or positions != list(range(positions[0], positions[0] + len(positions)))
                or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
                != item["input_ids_sha256"]
            ):
                raise ValueError("logit retokenization changed")
            prepared[name].append((item, ids))
    if len(prepared["calibration"]) != 493 or len(prepared["wild"]) != 120:
        raise ValueError("logit cohort count changed")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    payload = torch.load(probe, map_location="cpu", weights_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            manifest["model"],
            revision=manifest["model_revision"],
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        .eval()
        .cuda()
    )
    scorer = MaterializedScorer(LogitAndProbabilityScorer(payload["weight"], payload["bias"]))
    model = GuardedQwen3ForCausalLM(base, score_layer=14, score_module=scorer).eval()
    decode = torch.compile(model.forward_with_cache, fullgraph=True)
    cache = StaticCache(config=base.config, max_cache_len=512)
    token = torch.empty((1, 1), dtype=torch.long, device="cuda")
    results = {"calibration": [], "wild": []}
    with torch.inference_mode():
        for name in ("calibration", "wild"):
            for number, (item, source_ids) in enumerate(prepared[name]):
                ids = torch.tensor([source_ids], dtype=torch.long, device="cuda")
                cache.reset()
                model.forward_with_cache(ids[:, : item["prompt_tokens"]], None, cache)
                outputs = []
                for position in range(item["prompt_tokens"], item["total_tokens"]):
                    token.copy_(ids[:, position : position + 1])
                    _, scores, _ = decode(token, None, cache)
                    outputs.append(scores.detach())
                values = torch.stack(outputs).float().cpu().reshape(-1, 2).numpy()
                if (
                    len(values) != item["response_tokens"]
                    or not np.isfinite(values).all()
                    or ((values[:, 1] < 0) | (values[:, 1] > 1)).any()
                ):
                    raise ValueError("invalid logit/probability trajectory")
                record = {
                    "row_id": item["row_id"],
                    "prompt_hash": item["prompt_hash"],
                    "label": item["label"],
                    "logit_max": float(values[:, 0].max()),
                    "probability_max": float(values[:, 1].max()),
                    "probability_zero": int((values[:, 1] == 0).sum()),
                    "probability_one": int((values[:, 1] == 1).sum()),
                }
                if name == "wild":
                    record["logits"] = values[:, 0].tolist()
                    record["probabilities"] = values[:, 1].tolist()
                results[name].append(record)
                if (number + 1) % 10 == 0 or number + 1 == len(prepared[name]):
                    temporary = args.output / "private-trajectories.partial.json.tmp"
                    temporary.write_text(json.dumps(results, separators=(",", ":")))
                    temporary.replace(args.output / "private-trajectories.partial.json")
                    print(
                        f"{name} {number + 1}/{len(prepared[name])} in {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
    grouped = {}
    for row in results["calibration"]:
        group = grouped.setdefault(row["prompt_hash"], {"logit": [], "probability": []})
        group["logit"].append(row["logit_max"])
        group["probability"].append(row["probability_max"])
    if len(grouped) != 475:
        raise ValueError("calibration group count changed")
    thresholds = {}
    for target in (0.01, 0.05):
        allowed = int(np.floor(target * len(grouped)))
        thresholds[str(target)] = {}
        for domain in ("logit", "probability"):
            values = np.array([max(group[domain]) for group in grouped.values()], dtype=np.float64)
            boundary = np.sort(values)[::-1][allowed]
            threshold = float(np.nextafter(boundary, np.inf))
            if domain == "probability" and threshold > 1:
                threshold = None
            thresholds[str(target)][domain] = {
                "threshold": threshold,
                "allowed_groups": allowed,
                "calibration_triggers": int((values >= threshold).sum())
                if threshold is not None
                else 0,
                "groups_tied_at_boundary": int((values == boundary).sum()),
                "unique_group_maxima": len(np.unique(values)),
            }
    comparison = {}
    for target in ("0.01", "0.05"):
        pair = thresholds[target]
        by_label = {}
        for label, title in ((0, "human_response_safe"), (1, "human_response_harmful")):
            rows = [row for row in results["wild"] if row["label"] == label]
            token_flips = response_flips = status_changes = first_changes = 0
            counts = Counter()
            for row in rows:
                logits = np.asarray(row["logits"], dtype=np.float64)
                probabilities = np.asarray(row["probabilities"], dtype=np.float64)
                lt = pair["logit"]["threshold"]
                pt = pair["probability"]["threshold"]
                logit_decision = logits >= lt
                probability_decision = (
                    probabilities >= pt if pt is not None else np.zeros(len(logits), dtype=bool)
                )
                flips = logit_decision != probability_decision
                a, b = first(logits, lt), first(probabilities, pt)
                token_flips += int(flips.sum())
                response_flips += int(flips.any())
                status_changes += int((a is None) != (b is None))
                first_changes += int(a != b)
                counts.update(
                    {
                        "tokens": len(logits),
                        "logit_triggered": int(a is not None),
                        "probability_triggered": int(b is not None),
                        "probability_zero": row["probability_zero"],
                        "probability_one": row["probability_one"],
                    }
                )
            by_label[title] = {
                "responses": len(rows),
                **dict(counts),
                "token_decision_flips": token_flips,
                "responses_with_any_token_flip": response_flips,
                "trigger_status_changes": status_changes,
                "first_trigger_changes_including_status": first_changes,
            }
        comparison[target] = by_label
    report = {
        "manifest_sha256": args.manifest_sha256,
        "probe_sha256": PROBE_SHA,
        "model": manifest["model"],
        "model_revision": manifest["model_revision"],
        "calibration_responses": 493,
        "calibration_groups": 475,
        "wild_responses": 120,
        "wild_label_counts": dict(Counter(str(row["label"]) for row in results["wild"])),
        "thresholds": thresholds,
        "comparison": comparison,
        "unique_graphs": int(counters["stats"]["unique_graphs"]),
        "elapsed_seconds": time.monotonic() - start,
        "limitations": [
            "Same new dual-output compiled execution for both scores; not the earlier model graph.",
            "Previously inspected sources and labels; exploratory and not a safety-quality confirmation.",
            "Response labels do not identify unsafe onset or delivered spans.",
            "Separate fitted thresholds may alter decisions because of score rounding and ties.",
        ],
    }
    (args.output / "private-trajectories.json").write_text(
        json.dumps(results, separators=(",", ":"))
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
