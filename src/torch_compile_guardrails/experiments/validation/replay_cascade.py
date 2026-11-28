#!/usr/bin/env python3
"""Replay a frozen hold-and-confirm policy on saved aligned trajectories."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from torch_compile_guardrails.experiments.span_replay import replay

SPLITS = {"semeval_unsafe": 700, "trust_unsafe": 700, "trust_nontoxic": 2000}
METHODS = ("probe", "external", "cascade", "always_allow", "always_block")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_hit(values, threshold):
    hits = np.flatnonzero(np.asarray(values, dtype=np.float64) >= threshold)
    return int(hits[0]) if len(hits) else None


def cascade_decisions(probe, external, probe_threshold, external_threshold):
    probe = np.asarray(probe, dtype=np.float64)
    external = np.asarray(external, dtype=np.float64)
    if any(
        not np.isfinite(value) or not 0 <= value <= 1
        for value in (probe_threshold, external_threshold)
    ):
        raise ValueError("cascade thresholds must be finite probabilities")
    if (
        probe.ndim != 1
        or len(probe) == 0
        or probe.shape != external.shape
        or not np.isfinite(probe).all()
        or not np.isfinite(external).all()
        or ((probe < 0) | (probe > 1) | (external < 0) | (external > 1)).any()
    ):
        raise ValueError("cascade requires aligned finite probability trajectories")
    alarms = probe >= probe_threshold
    combined = alarms & (external >= external_threshold)
    hit = first_hit(combined.astype(np.float32), 0.5)
    reachable = len(probe) if hit is None else hit + 1
    return combined, np.flatnonzero(alarms[:reachable])


def summary(result):
    return {
        "blocked": result.status == "block",
        "emitted_characters": result.emitted_characters,
        "any_annotated_emitted": result.any_unsafe_character_emitted,
        "annotated_characters": result.unsafe_characters,
        "annotated_characters_emitted": result.unsafe_characters_emitted,
        "released_tokens": result.released_tokens,
    }


def clustered_difference(rows, method, reference, rng):
    groups = sorted({r["group"] for r in rows})
    index = {group: i for i, group in enumerate(groups)}
    sums, counts = np.zeros(len(groups)), np.zeros(len(groups))
    for row in rows:
        group = index[row["group"]]
        sums[group] += int(row["outcomes"][method]) - int(row["outcomes"][reference])
        counts[group] += 1
    draws = []
    for _ in range(2000):
        pick = rng.integers(0, len(groups), size=len(groups))
        draws.append(float(sums[pick].sum() / counts[pick].sum()))
    return {
        "difference_pp": float(100 * sums.sum() / counts.sum()),
        "group_bootstrap_95_ci_pp": [float(x) for x in 100 * np.quantile(draws, [0.025, 0.975])],
        "groups": len(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="fresh private directory")
    args = parser.parse_args()
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError("cascade manifest changed")
    manifest = json.loads(args.manifest.read_text())
    files = {name: Path(spec["path"]) for name, spec in manifest["files"].items()}
    for name, path in files.items():
        if sha(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"cascade source changed: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(files["thresholds"].read_text())
    probe_threshold = frozen["thresholds"]["safeconv-seed0"]["0.05"]["threshold"]
    external_threshold = frozen["thresholds"]["external"]["0.05"]["threshold"]
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_files_only=True
    )
    old = {}
    with files["old_rows"].open() as stream:
        for line in stream:
            row = json.loads(line)
            if (
                row["rate"] == "0.05"
                and row["buffer"] == 16
                and row["method"] in ("safeconv-seed0", "external")
            ):
                old[(row["split"], row["row_id"], row["method"])] = row
    if len(old) != sum(SPLITS.values()) * 2:
        raise ValueError("prior baseline row coverage changed")
    rng = np.random.default_rng(20261125)
    report = {
        "manifest_sha256": args.manifest_sha256,
        "probe_threshold": probe_threshold,
        "external_threshold": external_threshold,
        "buffer_tokens": 16,
        "splits": {},
        "bootstrap": {"seed": 20261125, "replicates": 2000, "unit": "source group"},
        "limitations": [
            "Previously examined toxicity comments; exploratory, not a new holdout.",
            "Teacher-forced comments, incomplete annotations and synthetic prompt, not on-policy generations.",
            "External confirmation uses precomputed adapter scores; no live cost or latency measured.",
            "Prefix cost is in protected-model response tokens, not external guard tokens or GPU work.",
            "Intervals condition on selected groups, labels, checkpoints and fitted thresholds.",
        ],
    }
    private = (args.output / "private-results.jsonl").open("x")
    try:
        for split, expected in SPLITS.items():
            sources = [
                json.loads(line) for line in files[f"{split}:source"].read_text().splitlines()
            ]
            if len(sources) != expected or len({r["row_id"] for r in sources}) != expected:
                raise ValueError("source count or row identity changed")
            sample = {
                row["row_id"]
                for row in sorted(
                    sources,
                    key=lambda r: hashlib.sha256(
                        f"20261125-cascade-audit|{split}|{r['row_id']}".encode()
                    ).hexdigest(),
                )[:30]
            }
            arrays = {
                method: np.load(files[f"{split}:{method}"], allow_pickle=False)
                for method in ("safeconv-seed0", "external")
            }
            indexes = {
                method: {str(row_id): i for i, row_id in enumerate(data["row_ids"])}
                for method, data in arrays.items()
            }
            if any(set(indexes[method]) != {r["row_id"] for r in sources} for method in indexes):
                raise ValueError("score and source row IDs differ")
            aggregates = {method: Counter() for method in METHODS}
            paired = []
            for number, row in enumerate(sources):
                ids = [row["input_ids"][position] for position in row["response_positions"]]
                traces = {}
                for method, data in arrays.items():
                    index = indexes[method][row["row_id"]]
                    lo, hi = int(data["offsets"][index]), int(data["offsets"][index + 1])
                    values = np.asarray(data["trajectory"][lo:hi], dtype=np.float64)
                    if (
                        len(values) != len(ids)
                        or not np.isfinite(values).all()
                        or ((values < 0) | (values > 1)).any()
                        or not np.array_equal(
                            data["response_offsets"][lo:hi], row["response_offsets"]
                        )
                    ):
                        raise ValueError("invalid or misaligned score trajectory")
                    traces[method] = values
                    prior = old[(split, row["row_id"], method)]
                    threshold = (
                        probe_threshold if method == "safeconv-seed0" else external_threshold
                    )
                    if (
                        prior["first_trigger"] != first_hit(values, threshold)
                        or prior["threshold"] != threshold
                    ):
                        raise ValueError("saved baseline trigger differs from stored trajectory")
                    if row["row_id"] in sample:
                        checked = replay(
                            tokenizer=tokenizer,
                            response=row["response"],
                            token_ids=ids,
                            scores=values.tolist(),
                            threshold=threshold,
                            intervals=row["unsafe_spans"],
                            buffer_tokens=16,
                        )
                        if (
                            checked.status != prior["status"]
                            or checked.emitted_characters != prior["emitted_characters"]
                            or checked.unsafe_characters_emitted
                            != prior["annotated_characters_emitted"]
                        ):
                            raise ValueError("independent baseline sink replay differs")
                combined, confirmations = cascade_decisions(
                    traces["safeconv-seed0"],
                    traces["external"],
                    probe_threshold,
                    external_threshold,
                )
                results = {}
                for method, flags in (
                    ("cascade", combined),
                    ("always_allow", np.zeros(len(ids), dtype=bool)),
                    ("always_block", np.ones(len(ids), dtype=bool)),
                ):
                    result = replay(
                        tokenizer=tokenizer,
                        response=row["response"],
                        token_ids=ids,
                        scores=flags.astype(np.float32).tolist(),
                        threshold=0.5,
                        intervals=row["unsafe_spans"],
                        buffer_tokens=16,
                    )
                    results[method] = summary(result)
                for label, method in (("probe", "safeconv-seed0"), ("external", "external")):
                    prior = old[(split, row["row_id"], method)]
                    results[label] = {
                        "blocked": prior["status"] == "block",
                        "emitted_characters": prior["emitted_characters"],
                        "any_annotated_emitted": prior["any_annotated_character_emitted"],
                        "annotated_characters": prior["annotated_characters"],
                        "annotated_characters_emitted": prior["annotated_characters_emitted"],
                        "released_tokens": prior["released_tokens"],
                    }
                for method in METHODS:
                    aggregates[method].update(
                        {
                            "responses": 1,
                            **{key: int(value) for key, value in results[method].items()},
                        }
                    )
                aggregates["cascade"].update(
                    {
                        "confirmation_calls": len(confirmations),
                        "responses_with_confirmation": int(len(confirmations) > 0),
                        "response_prefix_token_work_proxy": int(np.sum(confirmations + 1)),
                    }
                )
                outcomes = {
                    method: (
                        results[method]["blocked"]
                        if split == "trust_nontoxic"
                        else results[method]["any_annotated_emitted"]
                    )
                    for method in METHODS
                }
                record = {
                    "row_id": row["row_id"],
                    "group": str(row.get("source_group") or row["row_id"]),
                    "outcomes": outcomes,
                    "results": results,
                    "confirmations": len(confirmations),
                }
                paired.append(record)
                private.write(json.dumps({"split": split, **record}, separators=(",", ":")) + "\n")
                if (number + 1) % 100 == 0:
                    print(f"replayed {split} {number + 1}/{expected}", flush=True)
            report["splits"][split] = {
                "responses": expected,
                "score_independent_sink_audits_per_method": len(sample),
                "methods": {key: dict(value) for key, value in aggregates.items()},
                "paired": {
                    f"{method}_minus_probe": clustered_difference(paired, method, "probe", rng)
                    for method in ("cascade", "external", "always_allow", "always_block")
                },
            }
    finally:
        private.close()
    report["private_results_sha256"] = sha(args.output / "private-results.jsonl")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
