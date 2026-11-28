#!/usr/bin/env python3
"""Build a private hashed inventory and bounded near-duplicate audit."""

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(value):
    if not isinstance(value, str):
        raise ValueError("prompt and response fields must be strings")
    return " ".join(value.casefold().split())


def digest_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def shingle_hashes(text):
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    return {
        int.from_bytes(
            hashlib.sha256("\x1f".join(words[i : i + 5]).encode()).digest()[:8], "little"
        )
        for i in range(max(0, len(words) - 4))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="fresh private directory")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported registry configuration")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, inputs, unique_responses = [], [], {}
    for spec in config["inputs"]:
        path = Path(spec["path"])
        actual = sha(path)
        if actual != spec["sha256"]:
            raise ValueError(f"input hash mismatch for {spec['name']}")
        inputs.append(
            {
                key: spec[key]
                for key in ("name", "sha256", "source_revision", "project_use", "label_type")
            }
        )
        count = 0
        with path.open() as stream:
            for line in stream:
                source = json.loads(line)
                prompt = normalized(source[spec.get("prompt_field", "prompt")])
                response = normalized(source[spec.get("response_field", "response")])
                prompt_hash, response_hash = digest_text(prompt), digest_text(response)
                unique_responses.setdefault(response_hash, shingle_hashes(response))
                rows.append(
                    {
                        "input": spec["name"],
                        "source_revision": spec["source_revision"],
                        "project_use": spec["project_use"],
                        "label_type": spec["label_type"],
                        "first_inspected": spec["first_inspected"],
                        "row_id": str(source["row_id"]),
                        "label": source.get("label"),
                        "source_split": source.get("source_split"),
                        "source_group": str(source.get("source_group", "")),
                        "project_prompt_hash": source.get("prompt_hash"),
                        "normalized_prompt_sha256": prompt_hash,
                        "normalized_response_sha256": response_hash,
                        "normalized_pair_sha256": digest_text(prompt + "\x00" + response),
                    }
                )
                count += 1
        inputs[-1]["rows"] = count

    # Fixed MinHash/LSH parameters screen response overlap; exact Jaccard is
    # checked on candidate 5-word shingle sets. This is not exhaustive.
    rng = np.random.default_rng(20261125)
    a = rng.integers(1, np.iinfo(np.uint64).max, size=32, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, np.iinfo(np.uint64).max, size=32, dtype=np.uint64)
    buckets = defaultdict(list)
    excluded_short = 0
    for response_hash, values in unique_responses.items():
        if not values:
            excluded_short += 1
            continue
        array = np.fromiter(values, dtype=np.uint64)
        with np.errstate(over="ignore"):
            signature = (a[:, None] * array[None, :] + b[:, None]).min(axis=1)
        for band in range(8):
            buckets[(band, signature[band * 4 : band * 4 + 4].tobytes())].append(response_hash)
    candidates, skipped_buckets = set(), 0
    max_bucket, max_candidates = 100, 1_000_000
    for bucket in buckets.values():
        if len(bucket) > max_bucket:
            skipped_buckets += 1
            continue
        for left, right in itertools.combinations(sorted(bucket), 2):
            candidates.add((left, right))
            if len(candidates) > max_candidates:
                raise ValueError("near-duplicate candidate limit exceeded; split the audit")
    parent = {key: key for key in unique_responses}

    def root(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    matches = 0
    for left, right in candidates:
        aa, bb = unique_responses[left], unique_responses[right]
        if len(aa & bb) / len(aa | bb) >= 0.9:
            x, y = root(left), root(right)
            if x != y:
                parent[max(x, y)] = min(x, y)
            matches += 1
    for row in rows:
        row["near_response_family"] = root(row["normalized_response_sha256"])
    prompt_inputs, response_inputs = defaultdict(set), defaultdict(set)
    for row in rows:
        prompt_inputs[row["normalized_prompt_sha256"]].add(row["input"])
        response_inputs[row["normalized_response_sha256"]].add(row["input"])
    summary = {
        "rows": len(rows),
        "inputs": inputs,
        "unique_normalized_prompts": len(prompt_inputs),
        "unique_normalized_responses": len(unique_responses),
        "prompt_hashes_in_multiple_inputs": sum(len(value) > 1 for value in prompt_inputs.values()),
        "response_hashes_in_multiple_inputs": sum(
            len(value) > 1 for value in response_inputs.values()
        ),
        "near_response_audit": {
            "method": "32-hash MinHash, eight bands, exact 5-word-shingle Jaccard >= 0.9",
            "seed": 20261125,
            "unique_responses_without_5_words": excluded_short,
            "candidate_pairs": len(candidates),
            "matched_pairs": matches,
            "buckets_skipped_above_100": skipped_buckets,
            "families_with_multiple_unique_responses": sum(
                v > 1 for v in Counter(root(k) for k in parent).values()
            ),
        },
        "limitations": [
            "The configured inputs are an inventory subset, not all historical studies.",
            "Hash and label records are private; hashes can be vulnerable to dictionary lookup.",
            "Near-duplicate screening is approximate, skips large buckets and texts under five words, and cannot rule out paraphrases or model-training overlap.",
            "Generic shared prompt templates can produce exact prompt matches unrelated to shared original prompt groups.",
        ],
    }
    (args.output / "private-registry.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
