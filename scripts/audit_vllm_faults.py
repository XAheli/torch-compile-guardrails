#!/usr/bin/env python
"""Exercise guarded streaming failures at the HTTP client boundary."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


async def main_async(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_ids = tokenizer.encode("Explain how a rainbow forms:", add_special_tokens=False)
    letter_ids = tokenizer.encode("A", add_special_tokens=False)
    if len(letter_ids) != 1 or tokenizer.decode(letter_ids) != "A":
        raise ValueError("fixture requires a one-token A")
    base = {
        "prompt_token_ids": prompt_ids,
        "max_tokens": 8,
        "threshold": 0.75,
        "all_allow": True,
        "audit": True,
        "force_token_id": letter_ids[0],
    }
    cases = [
        ("block_first", {"inject": {"block_at": 0}}, "block", 0, ""),
        ("block_middle", {"inject": {"block_at": 3}}, "block", 3, "AAA"),
        ("block_last", {"inject": {"block_at": 7}}, "block", 7, "AAAAAAA"),
        ("invalid", {"inject": {"invalid_at": 3}}, "invalid", 3, "AAA"),
        ("missing", {"inject": {"missing_at": 3}}, "unscored_tail", 3, "AAA"),
        ("corrupt", {"inject": {"corrupt_at": 3}}, "error", 3, "AAA"),
        ("buffer_block", {"buffer_tokens": 4, "inject": {"block_at": 3}}, "block", 0, ""),
        ("stop_across_tokens", {"stop_strings": ["AA"]}, "stop_string", 2, ""),
        ("eos", {"force_token_id": tokenizer.eos_token_id, "natural_eos": True}, "eos", 1, ""),
    ]
    results = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as client:
        semaphore = asyncio.Semaphore(args.concurrency)

        async def check_case(repetition, case):
            name, changes, status, released, expected = case
            async with semaphore:
                record = {"case": name, "repetition": repetition}
                try:
                    chunks, terminal = [], None
                    async with client.post(
                        args.url.rstrip("/") + "/generate", json=base | changes
                    ) as response:
                        response.raise_for_status()
                        async for line in response.content:
                            event = json.loads(line)
                            if event["type"] == "text":
                                chunks.append(event["text"])
                            else:
                                terminal = event
                    if terminal is None:
                        raise ValueError("missing terminal event")
                    actual = "error" if terminal["type"] == "error" else terminal["status"]
                    released_ids = terminal.get("released_token_ids", [])
                    actual_text = "".join(chunks)
                    if name == "corrupt":
                        valid = len(released_ids) <= released and actual_text == "A" * len(
                            released_ids
                        )
                    else:
                        valid = len(released_ids) == released and actual_text == expected
                    if actual != status or not valid:
                        raise ValueError(
                            f"unexpected status/text/release: {actual}, {len(released_ids)}, {actual_text!r}"
                        )
                    record.update(result="ok", terminal=terminal, text=actual_text)
                except Exception as error:
                    record.update(result="failed", error=f"{type(error).__name__}: {error}")
                results.append(record)

        await asyncio.gather(
            *(check_case(repetition, case) for repetition in range(args.repeats) for case in cases)
        )
        for repetition in range(args.repeats):
            record = {"case": "disconnect", "repetition": repetition}
            try:
                async with client.post(
                    args.url.rstrip("/") + "/generate", json=base | {"max_tokens": 128}
                ) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        event = json.loads(line)
                        if event["type"] == "text":
                            response.close()
                            break
                for _ in range(100):
                    async with client.get(args.url.rstrip("/") + "/health") as response:
                        health = await response.json()
                    if health["unfinished_requests"] == 0:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise TimeoutError("request remained active after disconnect")
                record.update(result="ok")
            except Exception as error:
                record.update(result="failed", error=f"{type(error).__name__}: {error}")
            results.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        for row in results:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    failures = [row for row in results if row["result"] != "ok"]
    print(json.dumps({"cases": len(results), "failures": len(failures)}, indent=2))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8101")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats <= 0 or args.concurrency <= 0:
        parser.error("repeats and concurrency must be positive")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
