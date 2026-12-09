#!/usr/bin/env python
"""Select a small frozen workload that the load driver will cycle repeatedly."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--min-prompt-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.count <= 0 or not 0 < args.min_prompt_tokens <= args.max_prompt_tokens:
        parser.error("invalid count or prompt lengths")
    source = args.input.read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line]
    selected = [
        row
        for row in rows
        if args.min_prompt_tokens <= len(row["prompt_token_ids"]) <= args.max_prompt_tokens
    ][: args.count]
    if len(selected) != args.count or len({row["id"] for row in selected}) != args.count:
        raise ValueError("not enough unique workload rows")
    with args.output.open("x") as out:
        for row in selected:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({"rows": len(selected), "input_sha256": hashlib.sha256(source).hexdigest()}))


if __name__ == "__main__":
    main()
