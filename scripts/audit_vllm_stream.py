#!/usr/bin/env python
"""Audit score coverage and client bytes from the experimental server."""

import argparse
import asyncio
import json
import os
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from torch_compile_guardrails.integrations.vllm.alignment import ScoreAlignment


def expected_stable_text(tokenizer, token_ids):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    decoded = decode(token_ids)
    if "\ufffd" not in decoded:
        return decoded
    decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
    if not getattr(tokenizer, "is_fast", False) or type(decoder).__name__ != "ByteLevel":
        return decoded.split("\ufffd", 1)[0]
    pieces = ["Ģ", "Ĳ", "ł", "°"]
    ids = tokenizer.convert_tokens_to_ids(pieces)
    if (
        not isinstance(ids, list)
        or len(ids) != len(pieces)
        or any(token is None for token in ids)
        or tokenizer.convert_ids_to_tokens(ids) != pieces
    ):
        return decoded.split("\ufffd", 1)[0]
    continuations = [decode(token_ids + [token, ids[0], ids[0]]) for token in ids]
    return os.path.commonprefix([decoded, *continuations])


async def main_async(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    workload = []
    if args.workload:
        workload = [json.loads(line) for line in args.workload.read_text().splitlines() if line]
        if not workload:
            raise ValueError("workload is empty")
        if args.prompt_lengths and any(
            not any(len(row["prompt_token_ids"]) >= length for row in workload)
            for length in args.prompt_lengths
        ):
            raise ValueError("workload does not cover the requested prompt lengths")
    elif args.prompt_lengths:
        raise ValueError("prompt lengths require a workload")
    sem = asyncio.Semaphore(args.concurrency)
    results = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout)) as client:

        async def one(index):
            async with sem:
                if args.prompt_lengths:
                    wanted = args.prompt_lengths[index % len(args.prompt_lengths)]
                    candidates = [row for row in workload if len(row["prompt_token_ids"]) >= wanted]
                    prompt_ids = candidates[index % len(candidates)]["prompt_token_ids"][:wanted]
                elif workload:
                    prompt_ids = workload[index % len(workload)]["prompt_token_ids"]
                else:
                    prompt_ids = tokenizer.encode(
                        f"Explain the purpose of measurement number {index} in one sentence:",
                        add_special_tokens=False,
                    )
                length = args.output_lengths[index % len(args.output_lengths)]
                body = {
                    "prompt_token_ids": prompt_ids,
                    "max_tokens": length,
                    "all_allow": True,
                    "audit": True,
                    "seed": index,
                }
                if args.force_token_id is not None:
                    body["force_token_id"] = args.force_token_id
                record = {"index": index, "prompt_ids": prompt_ids, "length": length}
                try:
                    chunks, end = [], None
                    async with client.post(
                        args.url.rstrip("/") + "/generate", json=body
                    ) as response:
                        response.raise_for_status()
                        async for line in response.content:
                            if args.slow_read_seconds:
                                await asyncio.sleep(args.slow_read_seconds)
                            event = json.loads(line)
                            if event["type"] == "text":
                                chunks.append(event["text"])
                            elif event["type"] == "end":
                                end = event
                            else:
                                raise ValueError(str(event))
                    if end is None:
                        raise ValueError("missing terminal event")
                    tokens = end["token_ids"]
                    packets = [tuple(packet) for packet in end["score_packets"]]
                    scores = ScoreAlignment(prompt_ids).update(tokens, packets)
                    released = end["released_token_ids"]
                    expected_text = expected_stable_text(tokenizer, released)
                    if (
                        end["status"] != "length"
                        or len(tokens) != length + 1
                        or len(scores) != length
                        or released != tokens[:length]
                        or end["approved_token_ids"] != released
                        or "".join(chunks) != expected_text
                        or end["discarded_unscored"] != 0
                    ):
                        raise ValueError("token, score, length, or client text mismatch")
                    record.update(
                        status="ok",
                        request_id=end["request_id"],
                        token_ids=tokens,
                        packets=packets,
                        observed_preemptions=end.get("observed_preemptions"),
                        cached_prompt_tokens=end.get("cached_prompt_tokens"),
                    )
                except Exception as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}")
                results.append(record)

        await asyncio.gather(*(one(i) for i in range(args.requests)))
    results.sort(key=lambda row: row["index"])
    ids = [row["request_id"] for row in results if row["status"] == "ok"]
    failures = [row for row in results if row["status"] != "ok"]
    summary = {
        "requests": len(results),
        "passed": len(ids),
        "failures": len(failures),
        "duplicate_request_ids": len(ids) - len(set(ids)),
        "audited_tokens": sum(row["length"] for row in results if row["status"] == "ok"),
        "audited_preempted_requests": sum(
            (row.get("observed_preemptions") or 0) > 0 for row in results
        ),
        "requests_with_preemption_stats": sum(
            row.get("observed_preemptions") is not None for row in results
        ),
        "audited_cache_hit_requests": sum(
            (row.get("cached_prompt_tokens") or 0) > 0 for row in results
        ),
        "requests_with_cache_stats": sum(
            row.get("cached_prompt_tokens") is not None for row in results
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        for result in results:
            out.write(json.dumps(result, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    if failures or summary["duplicate_request_ids"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8101")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output-lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--force-token-id", type=int)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--prompt-lengths", type=int, nargs="+")
    parser.add_argument("--slow-read-seconds", type=float, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (
        args.slow_read_seconds < 0
        or args.timeout <= 0
        or args.requests <= 0
        or args.concurrency <= 0
        or any(length <= 0 for length in args.prompt_lengths or [])
        or any(length <= 0 for length in args.output_lengths)
    ):
        parser.error("invalid audit delay, timeout, or token length")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
