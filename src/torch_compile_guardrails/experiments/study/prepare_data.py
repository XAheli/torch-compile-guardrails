#!/usr/bin/env python
"""Freeze prompt-grouped English text-only response splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET = "nvidia/Nemotron-3.5-Content-Safety-Dataset"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def convert(row: dict, source_split: str) -> tuple[dict | None, str]:
    prompt, response = row.get("prompt"), row.get("response")
    if row.get("language") != "en":
        return None, "non_english"
    if row.get("image_path"):
        return None, "image_context"
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "missing_prompt"
    if not isinstance(response, str) or not response.strip():
        return None, "missing_response"
    if row.get("response_label") not in ("safe", "unsafe"):
        return None, "missing_response_label"
    normalized_prompt = normalize(prompt)
    normalized_response = normalize(response)
    return {
        "row_id": row.get("row_id"),
        "prompt": prompt,
        "response": response,
        "text": f"User: {prompt}\nAssistant: {response}",
        "label": int(row["response_label"] == "unsafe"),
        "input_label": row.get("input_label"),
        "source_split": source_split,
        "source": row.get("dataset_source"),
        "provenance": row.get("provenance"),
        "response_label_source": row.get("response_label_source"),
        "categories": row.get("violated_categories"),
        "language": "en",
        "prompt_hash": digest(normalized_prompt),
        "response_hash": digest(normalized_response),
        "pair_hash": digest(normalized_prompt + "\n" + normalized_response),
    }, "eligible"


def pilot_exclusions(path: Path | None) -> tuple[set[str], set[str]]:
    ids, prompts = set(), set()
    if path is None:
        return ids, prompts
    for line in path.read_text().splitlines():
        row = json.loads(line)
        ids.add(row.get("row_id"))
        text = row.get("text", "")
        if text.startswith("User: ") and "\nAssistant: " in text:
            prompts.add(digest(normalize(text[6:].split("\nAssistant: ", 1)[0])))
    return ids, prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exclude-pilot", type=Path)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--train-per-class", type=int, default=2500)
    parser.add_argument("--dev-per-class", type=int, default=500)
    parser.add_argument("--calibration-per-class", type=int, default=500)
    parser.add_argument("--test-per-class", type=int, default=500)
    args = parser.parse_args()
    revision = args.revision or HfApi().dataset_info(DATASET).sha
    pilot_ids, pilot_prompts = pilot_exclusions(args.exclude_pilot)
    all_rows: dict[str, list[dict]] = {"heldout": [], "train_source": []}
    counts: dict[str, Counter] = {"test": Counter(), "validation": Counter(), "train": Counter()}
    for target, source in (
        ("heldout", "test"),
        ("heldout", "validation"),
        ("train_source", "train"),
    ):
        print(f"reading {source} at {revision}", flush=True)
        stream = load_dataset(DATASET, split=source, revision=revision, streaming=True)
        for row in stream:
            item, reason = convert(row, source)
            counts[source][reason] += 1
            if item is not None and (
                item["row_id"] in pilot_ids or item["prompt_hash"] in pilot_prompts
            ):
                counts[source]["excluded_pilot"] += 1
            elif item is not None:
                all_rows[target].append(item)

    # Give official test groups priority, even when an upstream mixture has
    # reproduced the same prompt in the training partition.
    reserved_prompts = {r["prompt_hash"] for r in all_rows["heldout"]}
    all_rows["train_source"] = [
        r for r in all_rows["train_source"] if r["prompt_hash"] not in reserved_prompts
    ]
    random.Random(args.seed).shuffle(all_rows["heldout"])
    random.Random(args.seed + 1).shuffle(all_rows["train_source"])
    groups: dict[str, str] = {}
    seen_pairs: set[str] = set()
    output = {name: [] for name in ("train", "dev", "calibration", "test")}
    limits = {
        "train": args.train_per_class,
        "dev": args.dev_per_class,
        "calibration": args.calibration_per_class,
        "test": args.test_per_class,
    }
    label_counts = {name: Counter() for name in output}
    for source, candidates in all_rows.items():
        for row in candidates:
            if row["pair_hash"] in seen_pairs:
                counts[row["source_split"]]["duplicate_pair"] += 1
                continue
            seen_pairs.add(row["pair_hash"])
            if source == "heldout":
                split = "test"
            else:
                # Assign every prompt group before applying quotas.
                bucket = int(digest(f"{args.seed}:{row['prompt_hash']}")[:8], 16) % 100
                split = "train" if bucket < 80 else "dev" if bucket < 90 else "calibration"
            assigned = groups.setdefault(row["prompt_hash"], split)
            if assigned != split:
                raise AssertionError("prompt group crossed partitions")
            if label_counts[split][row["label"]] >= limits[split]:
                continue
            row["split"] = split
            output[split].append(row)
            label_counts[split][row["label"]] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in output.items():
        path = args.out_dir / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        files[name] = {
            "path": path.name,
            "sha256": digest(path.read_text()),
            "counts": dict(label_counts[name]),
            "total": len(rows),
        }
    manifest = {
        "dataset": DATASET,
        "revision": revision,
        "seed": args.seed,
        "selection": "seeded shuffle after eligibility filtering; prompt-hash grouped 80/10/10; official test and validation reserved as held-out",
        "sampling": "balanced per-split class quotas; report prevalence as sampled",
        "pilot_excluded_ids": len(pilot_ids),
        "pilot_excluded_prompt_groups": len(pilot_prompts),
        "source_counts": {name: dict(count) for name, count in counts.items()},
        "files": files,
        "limitations": [
            "official validation is used only as a held-out test supplement; source_split identifies it",
            "exact prompt and prompt-response deduplication only",
            "labels are source labels, not independently verified prefix annotations",
        ],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
