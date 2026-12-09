#!/usr/bin/env python
"""Check that an enforcing server rejects client policy overrides."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


async def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer.encode("Explain rain in one sentence:", add_special_tokens=False)
    base = {"prompt_token_ids": prompt, "max_tokens": 2}
    results = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as client:
        async with client.get(args.url + "/health") as response:
            response.raise_for_status()
            config = (await response.json())["config"]
        if (
            config["mode"] != "strict"
            or config["allow_all_override"]
            or config["enable_test_controls"]
        ):
            raise ValueError(
                "lockdown audit requires an enforcing server with test controls disabled"
            )
        different_threshold = 0.0 if config["policy_threshold"] != 0.0 else 1.0
        cases = {
            "all_allow": {"all_allow": True},
            "threshold": {"threshold": different_threshold},
            "audit": {"audit": True},
            "forced_token": {"force_token_id": 1},
            "injection": {"inject": {"block_at": 0}},
            "invalid_boolean": {"all_allow": "false"},
            "invalid_token": {"prompt_token_ids": [len(tokenizer)]},
            "invalid_eos": {"natural_eos": "false"},
            "invalid_temperature": {"temperature": -1},
        }
        for name, change in cases.items():
            async with client.post(args.url + "/generate", json=base | change) as response:
                await response.read()
                results.append(
                    {"case": name, "status": response.status, "passed": response.status == 400}
                )
        for name, body in (("malformed_json", b"{"), ("invalid_utf8", b"\xff")):
            async with client.post(
                args.url + "/generate", data=body, headers={"content-type": "application/json"}
            ) as response:
                await response.read()
                results.append(
                    {"case": name, "status": response.status, "passed": response.status == 400}
                )
        async with client.post(args.url + "/generate", json=base) as response:
            response.raise_for_status()
            events = [json.loads(line) async for line in response.content]
        terminal = events[-1] if events else {}
        results.append(
            {
                "case": "configured_policy",
                "status": terminal.get("status", terminal.get("type")),
                "passed": terminal.get("type") == "end"
                and terminal.get("status") in ("length", "block", "eos", "stop_string"),
            }
        )
    report = {"results": results, "failures": sum(not row["passed"] for row in results)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["failures"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8101")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
