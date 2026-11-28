#!/usr/bin/env python3
"""Time and cross-check an opt-in growing ByteLevel decode cache."""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

from torch_compile_guardrails.serve import ApprovedTextSink
from torch_compile_guardrails.serve.bytelevel_decode import IncrementalByteLevelTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    templates = {
        "ascii": "Hello, this small example demonstrates streaming text. ",
        "unicode": "Hello, café and 🌍 demonstrate streaming text. ",
    }
    unit = {
        key: tokenizer.encode(value, add_special_tokens=False) for key, value in templates.items()
    }
    if any(not values for values in unit.values()):
        raise ValueError("synthetic tokenizer input is empty")
    cases = [(name, n) for name in templates for n in (128, 512, 2048, 4096)]
    output = {
        "model": MODEL,
        "revision": REVISION,
        "kind": "synthetic CPU sink timing",
        "cases": {},
        "rounds": 5,
        "notes": [
            "Full callback chunk sequences were compared exactly.",
            "The candidate permanently falls back on non-ASCII, incomplete-byte or added tokens.",
            "Timings exclude model, host-to-device transfer, networking, and scheduling.",
        ],
    }
    for name, n in cases:
        ids = (unit[name] * (n // len(unit[name]) + 1))[:n]

        def measure(candidate, ids=ids):
            wrapped = IncrementalByteLevelTokenizer(tokenizer) if candidate else tokenizer
            chunks = []
            sink = ApprovedTextSink(wrapped, chunks.append)
            started = time.perf_counter()
            for token in ids:
                sink.push(token)
            sink.finish(complete=True)
            elapsed = (time.perf_counter() - started) * 1000
            return elapsed, chunks, getattr(wrapped, "used_fallback", False)

        measurements = {"reference": [], "cached": []}
        for rnd in range(5):
            order = [False, True]
            random.Random(20261125 + n + rnd).shuffle(order)
            values = {candidate: measure(candidate) for candidate in order}
            if values[False][1] != values[True][1]:
                raise ValueError(f"callback mismatch for {name}/{n}/round {rnd}")
            for candidate, label in ((False, "reference"), (True, "cached")):
                measurements[label].append(values[candidate][0])
        full_text = "".join(values[False][1])
        output["cases"][f"{name}-{n}"] = {
            "tokens": n,
            "text_sha256": hashlib.sha256(full_text.encode()).hexdigest(),
            "used_fallback": values[True][2],
            "round_ms": measurements,
            "median_ms": {key: statistics.median(value) for key, value in measurements.items()},
        }
        print(f"completed {name}/{n}", flush=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
