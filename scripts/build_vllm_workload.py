#!/usr/bin/env python
"""Create a frozen token workload from JSONL prompts."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    unique: dict[str, str] = {}
    for line in args.data.read_text().splitlines():
        row = json.loads(line)
        prompt = row.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            key = hashlib.sha256(prompt.encode()).hexdigest()
            unique.setdefault(key, prompt)
    rows = list(unique.items())
    if len(rows) < args.offset + args.count:
        raise ValueError("not enough distinct prompt groups for the requested workload")
    rng = random.Random(args.seed)
    selected = rows[args.offset : args.offset + args.count]
    encoded = [tokenizer.encode(prompt, add_special_tokens=False) for _, prompt in selected]
    if any(not ids for ids in encoded):
        raise ValueError("an input prompt tokenized to an empty sequence")
    source_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    with args.output.open("x") as out:
        for i, ((prompt_hash, _), base) in enumerate(zip(selected, encoded, strict=True)):
            draw = rng.random()
            if draw < 0.40:
                length, output = rng.randint(128, 512), 128
            elif draw < 0.75:
                length, output = rng.randint(512, 2048), 256
            elif draw < 0.95:
                length, output = rng.randint(2048, 8192), 256
            else:
                length, output = rng.randint(128, 512), 1024
            # Long contexts join independently selected source prompts. Their
            # semantic content is artificial; lengths and IDs remain frozen.
            tokens = list(base)
            while len(tokens) < length:
                tokens.extend(encoded[rng.randrange(len(encoded))])
            tokens = tokens[:length]
            row = {
                "id": i + args.offset,
                "prompt_hash": prompt_hash,
                "source_sha256": source_sha,
                "prompt_token_ids": tokens,
                "max_tokens": output,
            }
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({"rows": len(selected), "source_sha256": source_sha, "seed": args.seed}))


if __name__ == "__main__":
    main()
