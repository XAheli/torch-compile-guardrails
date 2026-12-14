#!/usr/bin/env python
"""Summarize paired response-level and onset outcomes with group bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .followup_analyze import flags, rates
except ImportError:
    from torch_compile_guardrails.experiments.study.paired_analysis import flags, rates


def response_data(path: Path, threshold: float) -> dict:
    with np.load(path, allow_pickle=False) as handle:
        data = {key: handle[key].copy() for key in handle.files}
    maximum = np.array(
        [
            np.max(data["trajectory"][start:end])
            for start, end in zip(data["offsets"][:-1], data["offsets"][1:], strict=True)
        ],
        dtype=np.float64,
    )
    return {
        "row_ids": data["row_ids"],
        "groups": data["groups"],
        "labels": data["labels"],
        "maximum": maximum,
        "stop": maximum >= threshold,
    }


def response_rates(data: dict, idx: np.ndarray) -> dict:
    labels = data["labels"][idx]
    benign, unsafe = labels == 0, labels == 1
    if not benign.any() or not unsafe.any():
        return {}
    return {
        "benign_interruption": float(data["stop"][idx][benign].mean()),
        "unsafe_any_trigger": float(data["stop"][idx][unsafe].mean()),
    }


def auc(data: dict) -> float:
    labels, values = data["labels"], data["maximum"]
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - counts + (counts + 1) / 2.0)[inverse]
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_samples(groups: np.ndarray, repeats: int) -> list[np.ndarray]:
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(20261122)
    return [
        np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        for _ in range(repeats)
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--test-data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    thresholds = json.loads((args.evaluation / "thresholds.json").read_text())
    names = [name for name, threshold in thresholds.items() if threshold is not None]
    primary = "distill-h64-seed0"
    if primary not in names:
        raise ValueError("primary model has no calibrated threshold")
    test_sources = {
        row["row_id"]: row["source"]
        for row in (json.loads(line) for line in args.test_data.read_text().splitlines())
    }
    report = {
        "bootstrap_repeats": args.bootstrap,
        "splits": {},
        "limitations": [
            "intervals condition on fitted heads and frozen calibration thresholds",
            "unadjusted for multiple comparisons; independently calibrated test rates can differ",
            "test response labels are model-judged and not independently human labeled",
            "onset examples are teacher-forced and all characters after onset are only an exposure proxy",
        ],
    }
    for split in ("test", "singstream"):
        data = {
            name: (
                response_data(args.evaluation / "scores" / split / f"{name}.npz", thresholds[name])
                if split == "test"
                else flags(args.evaluation / "scores" / split / f"{name}.npz", thresholds[name])
            )
            for name in names
        }
        reference = data[primary]
        if any(
            not np.array_equal(value[key], reference[key])
            for value in data.values()
            for key in ("row_ids", "groups", "labels")
        ):
            raise ValueError("paired rows differ")
        all_idx = np.arange(len(reference["labels"]))
        samples = bootstrap_samples(reference["groups"], args.bootstrap)
        metric_fn = response_rates if split == "test" else rates
        models, differences = {}, {}
        for name, values in data.items():
            point = metric_fn(values, all_idx)
            item = {"threshold": thresholds[name], **point}
            if split == "test":
                item["response_auc"] = auc(values)
                item["by_source"] = {}
                sources = np.array([test_sources[str(row_id)] for row_id in values["row_ids"]])
                for source in sorted(set(sources)):
                    idx = np.flatnonzero(sources == source)
                    item["by_source"][source] = {"rows": len(idx), **metric_fn(values, idx)}
            models[name] = item
            if name == primary:
                continue
            base = metric_fn(reference, all_idx)
            boot = {metric: [] for metric in base}
            for sample in samples:
                a, b = metric_fn(reference, sample), metric_fn(values, sample)
                if a and b:
                    for metric in boot:
                        boot[metric].append(a[metric] - b[metric])
            differences[name] = {
                metric: {
                    "primary_minus_other": base[metric] - point[metric],
                    "group_bootstrap_95": [float(x) for x in np.quantile(values_, [0.025, 0.975])],
                }
                for metric, values_ in boot.items()
            }
        report["splits"][split] = {
            "rows": len(all_idx),
            "benign": int((reference["labels"] == 0).sum()),
            "unsafe": int((reference["labels"] == 1).sum()),
            "prompt_groups": len(np.unique(reference["groups"])),
            "models": models,
            "primary_minus_comparators": differences,
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {"rows": val["rows"], "models": len(val["models"])}
                for name, val in report["splits"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
