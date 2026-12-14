#!/usr/bin/env python3
"""Compare reference and cached sink callbacks using the real tokenizer."""

import argparse
import json
import random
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
    cases = []
    for text in (
        "Plain ASCII and STOP afterwards.",
        "Partial emoji 🌍 and café STOP",
        "नमस्ते 世界 👩‍💻 STOP",
    ):
        ids = tokenizer.encode(text, add_special_tokens=False)
        cases.append((ids, ["STOP"]))
        for length in range(1, min(len(ids), 12) + 1):
            cases.append((ids[:length], ["STOP"]))
    added = list(tokenizer.get_added_vocab().values())
    if added:
        cases.append(([tokenizer.encode("hello", add_special_tokens=False)[0], added[0]], []))
    rng = random.Random(20261125)
    for _ in range(500):
        cases.append(
            (
                [rng.randrange(tokenizer.vocab_size) for _ in range(rng.randint(1, 64))],
                rng.choice([[], ["STOP"], ["the"], ["é"]]),
            )
        )
    fallbacks, tokens, stopped = 0, 0, 0
    for ids, stops in cases:
        reference_chunks, candidate_chunks = [], []
        wrapper = IncrementalByteLevelTokenizer(tokenizer)
        reference = ApprovedTextSink(tokenizer, reference_chunks.append, stops)
        candidate = ApprovedTextSink(wrapper, candidate_chunks.append, stops)
        for token in ids:
            expected, actual = reference.push(token), candidate.push(token)
            tokens += 1
            if expected != actual or reference_chunks != candidate_chunks:
                raise ValueError("reference and cached token-by-token delivery differ")
            if expected:
                stopped += 1
                break
        reference.finish(complete=True)
        candidate.finish(complete=True)
        if reference_chunks != candidate_chunks or reference.emitted != candidate.emitted:
            raise ValueError("reference and cached completed delivery differ")
        fallbacks += int(wrapper.used_fallback)
    report = {
        "model": MODEL,
        "revision": REVISION,
        "cases": len(cases),
        "tokens_observed": tokens,
        "fallback_cases": fallbacks,
        "stopped_cases": stopped,
        "seed": 20261125,
        "result": "equal callback chunks and emitted text for every tested step",
        "limitations": [
            "Finite synthetic sequences on one tokenizer, not an exhaustive proof.",
            "The candidate remains opt-in and falls back on non-ASCII or added tokens.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
