#!/usr/bin/env python
"""Compare matched workload runs and bootstrap over paired server sessions."""

import argparse
import json
import random
import statistics
from pathlib import Path


def quantile(values, probability):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * probability)]


def validate_session_pair(left, right):
    for key in (
        "workload_sha256",
        "driver_sha256",
        "seed",
        "configured_rate",
        "measurement_seconds",
        "force_token_id",
        "all_allow",
        "natural_eos",
        "buffer_tokens",
        "threshold",
        "client_host",
        "client_python",
    ):
        if left[key] != right[key]:
            raise ValueError(f"paired sessions differ in {key}")
    for key, default in (("inject_block_rate", 0), ("inject_block_fraction", 0.5)):
        if left.get(key, default) != right.get(key, default):
            raise ValueError(f"paired sessions differ in {key}")
    if left.get("resource_interval_seconds") != right.get("resource_interval_seconds"):
        raise ValueError("paired client sampling intervals differ")
    if left.get("client_keepalive_seconds", 15) != right.get("client_keepalive_seconds", 15):
        raise ValueError("paired client keepalive settings differ")
    if left.get("client_fd_soft_limit") != right.get("client_fd_soft_limit"):
        raise ValueError("paired client file-descriptor limits differ")
    for key in ("model_id", "model_revision", "torch", "torch_git", "cuda", "vllm", "host"):
        if left["server"][key] != right["server"][key]:
            raise ValueError(f"paired servers differ in {key}")
    if left["server"].get("file_descriptor_limits") != right["server"].get(
        "file_descriptor_limits"
    ):
        raise ValueError("paired server file-descriptor limits differ")
    if left["server"].get("stats_interval_seconds") != right["server"].get(
        "stats_interval_seconds"
    ):
        raise ValueError("paired server statistics intervals differ")
    for key in (
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "prefix_caching",
        "chunked_prefill",
        "enforce_eager",
        "compilation_mode",
        "cudagraph_mode",
        "policy_threshold",
        "num_gpu_blocks_override",
        "engine_stats",
        "cudagraph_metrics",
        "server_keepalive_seconds",
        "server_fd_limit",
    ):
        if left["server"]["config"].get(key) != right["server"]["config"].get(key):
            raise ValueError(f"paired engine configurations differ in {key}")
    for key in ("server", "alignment", "scorer", "selection", "packing", "policy"):
        if left["server"]["source_sha256"].get(key) != right["server"]["source_sha256"].get(key):
            raise ValueError(f"paired integration sources differ in {key}")
    if left["server"].get("probe_kind") and right["server"].get("probe_kind"):
        for key in ("probe_kind", "probe_sha256", "score_layer"):
            if left["server"].get(key) != right["server"].get(key):
                raise ValueError(f"paired guardrail configurations differ in {key}")


def validate_session_group(sessions):
    if len({row["seed"] for row in sessions}) != len(sessions):
        raise ValueError("session seeds must be distinct")
    reference = sessions[0]
    for row in sessions[1:]:
        validate_session_pair(reference, {**row, "seed": reference["seed"]})
        if reference["server"]["source_sha256"] != row["server"]["source_sha256"]:
            raise ValueError("session server sources differ")
        for key in (
            "mode",
            "probe_kind",
            "probe_sha256",
            "score_layer",
            "head_backend",
            "head_execution",
            "packed_copy",
            "select_rows",
        ):
            if reference["server"].get(key) != row["server"].get(key):
                raise ValueError(f"session condition differs in {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True, type=Path)
    parser.add_argument("--candidate", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = [json.loads(path.read_text()) for path in args.baseline]
    candidate = [json.loads(path.read_text()) for path in args.candidate]
    if len(baseline) != len(candidate):
        raise ValueError("supply the same number of paired sessions")
    for left, right in zip(baseline, candidate, strict=True):
        validate_session_pair(left, right)
    validate_session_group(baseline)
    validate_session_group(candidate)
    rng = random.Random(args.seed)
    result = {"paired_sessions": len(baseline), "comparisons": {}}
    for name, extract in {
        "first_text_p50_ms": lambda row: row["first_text_ms"]["p50"],
        "first_text_p95_ms": lambda row: row["first_text_ms"]["p95"],
        "completion_p50_ms": lambda row: row["completion_ms"]["p50"],
        "completion_p95_ms": lambda row: row["completion_ms"]["p95"],
        "slo_goodput": lambda row: row["slo_goodput_per_second_including_drain"],
        "released_tokens_per_second": lambda row: row.get(
            "terminal_reported_released_tokens_per_second_including_drain"
        ),
        "visible_bytes_per_second": lambda row: row.get("visible_bytes_per_second_including_drain"),
    }.items():
        left = [extract(row) for row in baseline]
        right = [extract(row) for row in candidate]
        if any(value is None for value in left + right):
            continue
        differences = [b - a for a, b in zip(left, right, strict=True)]
        entry = {
            "baseline_session_median": statistics.median(left),
            "candidate_session_median": statistics.median(right),
            "median_paired_session_difference": statistics.median(differences),
            "paired_session_differences": differences,
        }
        if len(differences) >= 3:
            samples = [
                statistics.median(rng.choices(differences, k=len(differences))) for _ in range(5000)
            ]
            entry["conditional_session_bootstrap_95"] = [
                quantile(samples, 0.025),
                quantile(samples, 0.975),
            ]
        result["comparisons"][name] = entry
    paired_deltas = []
    paired_counts = []
    hash_matches = 0
    hash_pairs = 0
    text_hash_matches = 0
    terminal_counts = [{}, {}]
    token_counts = [{}, {}]
    allowed = ("length", "stop", "eos", "stop_string")
    for left_path, right_path in zip(args.baseline, args.candidate, strict=True):
        left = [
            json.loads(line)
            for line in (left_path.parent / "requests.jsonl").read_text().splitlines()
        ]
        right = [
            json.loads(line)
            for line in (right_path.parent / "requests.jsonl").read_text().splitlines()
        ]
        if len(left) != len(right):
            raise ValueError("paired sessions contain different request counts")
        differences = []
        for a, b in zip(left, right, strict=True):
            if (a["index"], a["workload_id"]) != (b["index"], b["workload_id"]):
                raise ValueError("paired request manifest differs")
            if (
                a["outcome"] in allowed
                and b["outcome"] in allowed
                and a["first_text_ms"] is not None
                and b["first_text_ms"] is not None
            ):
                differences.append(b["first_text_ms"] - a["first_text_ms"])
            ha = a.get("terminal", {}).get("approved_token_sha256")
            hb = b.get("terminal", {}).get("approved_token_sha256")
            if ha is not None and hb is not None:
                hash_pairs += 1
                hash_matches += ha == hb
                text_hash_matches += a["text_sha256"] == b["text_sha256"]
            for side, record in enumerate((a, b)):
                outcome = record["outcome"]
                terminal_counts[side][outcome] = terminal_counts[side].get(outcome, 0) + 1
                for key in (
                    "sampled_tokens",
                    "approved_tokens",
                    "released_tokens",
                    "discarded_unscored",
                    "discarded_approved",
                ):
                    value = record.get("terminal", {}).get(key)
                    if value is not None:
                        token_counts[side][key] = token_counts[side].get(key, 0) + value
        paired_deltas.append(statistics.median(differences) if differences else None)
        paired_counts.append(len(differences))
    result["paired_first_text_median_ms_by_session"] = paired_deltas
    result["paired_first_text_request_counts"] = paired_counts
    result["approved_token_hashes"] = {"matched": hash_matches, "pairs": hash_pairs}
    result["output_text_hashes"] = {"matched": text_hash_matches, "pairs": hash_pairs}
    result["terminal_outcomes"] = {"baseline": terminal_counts[0], "candidate": terminal_counts[1]}
    result["terminal_reported_token_counts"] = {
        "baseline": token_counts[0],
        "candidate": token_counts[1],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
