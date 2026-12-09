#!/usr/bin/env python
"""Measure open-loop streaming latency against the experimental server."""

import argparse
import asyncio
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

import aiohttp


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def injected_block_position(seed, index, max_tokens, rate, fraction):
    draw = int.from_bytes(hashlib.sha256(f"{seed}:{index}".encode()).digest()[:8], "big")
    if draw / 2**64 >= rate:
        return None
    return min(int(max_tokens * fraction), max_tokens - 1)


async def sample_client_resources(path: Path, interval: float):
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    with path.open("x") as out:
        while True:
            status = read("/proc/self/status") or ""
            rss = next((line for line in status.splitlines() if line.startswith("VmRSS:")), None)
            try:
                open_fds = len(list(Path("/proc/self/fd").iterdir()))
            except OSError:
                open_fds = None
            row = {
                "unix_time_s": time.time(),
                "monotonic_s": time.monotonic(),
                "gpu": [],
                "nvidia_smi_status": None,
                "process_cpu_seconds": time.process_time(),
                "process_rss_bytes": int(rss.split()[1]) * 1024 if rss else None,
                "open_file_descriptors": open_fds,
                "cgroup_cpu_stat": read("/sys/fs/cgroup/cpu.stat"),
                "cgroup_cpu_max": read("/sys/fs/cgroup/cpu.max"),
                "cgroup_memory_current": read("/sys/fs/cgroup/memory.current"),
            }
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            out.flush()
            await asyncio.sleep(interval)


async def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest_bytes = args.workload.read_bytes()
    workload = [json.loads(line) for line in manifest_bytes.splitlines() if line]
    if not workload or args.rate <= 0 or args.duration <= 0:
        raise ValueError("workload, rate, and duration must be positive")
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard_limit != resource.RLIM_INFINITY and hard_limit < args.client_fd_limit:
        raise ValueError("client file-descriptor hard limit is too low")
    if soft_limit != resource.RLIM_INFINITY and soft_limit < args.client_fd_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (args.client_fd_limit, hard_limit))
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    rng = random.Random(args.seed)
    arrivals = []
    elapsed = 0.0
    while True:
        elapsed += rng.expovariate(args.rate)
        if elapsed >= args.duration:
            break
        arrivals.append(elapsed)
    order = list(range(len(workload)))
    rng.shuffle(order)
    records: list[dict] = []
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=0, keepalive_timeout=args.client_keepalive_seconds)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async with session.get(args.url.rstrip("/") + "/health") as response:
            response.raise_for_status()
            server_metadata = await response.json()

        async def send(index: int, scheduled: float) -> None:
            item = workload[order[index % len(order)]]
            start = time.monotonic()
            record = {
                "index": index,
                "workload_id": item["id"],
                "scheduled_s": scheduled,
                "send_s": start - origin,
                "send_lag_ms": (start - origin - scheduled) * 1000,
                "prompt_tokens": len(item["prompt_token_ids"]),
                "max_tokens": item["max_tokens"],
                "first_text_ms": None,
                "completion_ms": None,
                "chunk_gaps_ms": [],
                "chunk_bytes": [],
                "http_status": None,
                "outcome": "unknown",
            }
            body = {
                "prompt_token_ids": item["prompt_token_ids"],
                "max_tokens": item["max_tokens"],
                "seed": args.seed + index,
                "temperature": 0,
                "all_allow": args.all_allow,
                "natural_eos": args.natural_eos,
                "buffer_tokens": args.buffer_tokens,
                "threshold": args.threshold,
            }
            if args.force_token_id is not None:
                body["force_token_id"] = args.force_token_id
            position = injected_block_position(
                args.seed,
                index,
                item["max_tokens"],
                args.inject_block_rate,
                args.inject_block_fraction,
            )
            if position is not None:
                body["inject"] = {"block_at": position}
                record["injected_block_position"] = position
            last_text = None
            digest = hashlib.sha256()
            try:
                async with session.post(args.url.rstrip("/") + "/generate", json=body) as response:
                    record["http_status"] = response.status
                    if response.status != 200:
                        record["outcome"] = "http_error"
                        record["error"] = (await response.text())[:300]
                    else:
                        async for line in response.content:
                            event = json.loads(line)
                            now = time.monotonic()
                            if event["type"] == "text" and event["text"]:
                                text = event["text"].encode()
                                digest.update(text)
                                record["chunk_bytes"].append(len(text))
                                if last_text is None:
                                    record["first_text_ms"] = (now - start) * 1000
                                else:
                                    record["chunk_gaps_ms"].append((now - last_text) * 1000)
                                last_text = now
                            elif event["type"] == "end":
                                record["outcome"] = event["status"]
                                record["terminal"] = event
                            elif event["type"] == "error":
                                record["outcome"] = "server_error"
                                record["error"] = event.get("error")
                        if record["outcome"] == "unknown":
                            record["outcome"] = "missing_terminal"
            except asyncio.CancelledError:
                record["outcome"] = "drain_timeout"
            except Exception as error:
                record["outcome"] = "client_error"
                record["error"] = f"{type(error).__name__}: {error}"
            finally:
                record["completion_ms"] = (time.monotonic() - start) * 1000
                record["last_text_ms"] = (last_text - start) * 1000 if last_text else None
                record["text_sha256"] = digest.hexdigest()
                records.append(record)

        origin_unix = time.time()
        origin = time.monotonic()
        sampler = asyncio.create_task(
            sample_client_resources(args.output / "client-resources.jsonl", args.resource_interval)
        )
        tasks = []
        for i, arrival in enumerate(arrivals):
            await asyncio.sleep(max(0.0, origin + arrival - time.monotonic()))
            tasks.append(asyncio.create_task(send(i, arrival)))
        remaining = max(0.0, origin + args.duration - time.monotonic())
        await asyncio.sleep(remaining)
        outstanding_at_end = sum(not task.done() for task in tasks)
        _, pending = (
            await asyncio.wait(tasks, timeout=args.drain_timeout) if tasks else (set(), set())
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        wall_duration = time.monotonic() - origin
        sampler.cancel()
        sampler_result = (await asyncio.gather(sampler, return_exceptions=True))[0]
        if isinstance(sampler_result, Exception):
            raise sampler_result

    records.sort(key=lambda record: record["index"])
    with (args.output / "requests.jsonl").open("x") as out:
        for record in records:
            out.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    outcomes = Counter(row["outcome"] for row in records)
    nonpolicy_errors = sum(
        count
        for outcome, count in outcomes.items()
        if outcome not in ("length", "stop", "eos", "stop_string", "block")
    )
    allowed = [row for row in records if row["outcome"] in ("length", "stop", "eos", "stop_string")]
    first = [row["first_text_ms"] for row in allowed if row["first_text_ms"] is not None]
    completion = [row["completion_ms"] for row in allowed]
    gaps = [gap for row in allowed for gap in row["chunk_gaps_ms"]]
    sampled_tokens = sum(row.get("terminal", {}).get("sampled_tokens", 0) for row in records)
    released_tokens = sum(row.get("terminal", {}).get("released_tokens", 0) for row in records)
    visible_bytes = sum(sum(row["chunk_bytes"]) for row in records)
    client_samples = [
        json.loads(line)
        for line in (args.output / "client-resources.jsonl").read_text().splitlines()
    ]
    sampled_fds = [
        row["open_file_descriptors"]
        for row in client_samples
        if row["open_file_descriptors"] is not None
    ]
    preemptions = [
        row["terminal"]["observed_preemptions"]
        for row in records
        if row.get("terminal", {}).get("observed_preemptions") is not None
    ]
    cache_hits = [
        row["terminal"]["cached_prompt_tokens"]
        for row in records
        if row.get("terminal", {}).get("cached_prompt_tokens") is not None
    ]
    slo_met = []
    for row in allowed:
        first_budget = 500 if row["prompt_tokens"] <= 2048 else 2000
        released = row.get("terminal", {}).get("released_tokens", 0)
        if (
            row["first_text_ms"] is not None
            and row["first_text_ms"] <= first_budget
            and row["completion_ms"] <= first_budget + 50 * released
        ):
            slo_met.append(row)
    summary = {
        "workload_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "seed": args.seed,
        "server": server_metadata,
        "client_host": platform.node(),
        "client_python": platform.python_version(),
        "client_keepalive_seconds": args.client_keepalive_seconds,
        "client_fd_soft_limit": soft_limit,
        "client_fd_hard_limit": hard_limit,
        "client_fd_sample_max": max(sampled_fds) if sampled_fds else None,
        "resource_interval_seconds": args.resource_interval,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_allow": args.all_allow,
        "natural_eos": args.natural_eos,
        "buffer_tokens": args.buffer_tokens,
        "threshold": args.threshold,
        "force_token_id": args.force_token_id,
        "inject_block_rate": args.inject_block_rate,
        "inject_block_fraction": args.inject_block_fraction,
        "planned_injected_blocks": sum("injected_block_position" in row for row in records),
        "configured_rate": args.rate,
        "measurement_seconds": args.duration,
        "measurement_start_unix_s": origin_unix,
        "wall_seconds_including_drain": wall_duration,
        "scheduled_requests": len(arrivals),
        "recorded_requests": len(records),
        "outstanding_at_window_end": outstanding_at_end,
        "outcomes": dict(outcomes),
        "nonpolicy_errors": nonpolicy_errors,
        "nonpolicy_error_rate": nonpolicy_errors / len(records) if records else 0,
        "slo_allowed_completions": len(slo_met),
        "slo_goodput_per_second_including_drain": len(slo_met) / wall_duration,
        "first_text_ms": {
            "n": len(first),
            "p50": percentile(first, 0.5),
            "p95": percentile(first, 0.95),
            "p99": percentile(first, 0.99),
        },
        "completion_ms": {
            "n": len(completion),
            "p50": percentile(completion, 0.5),
            "p95": percentile(completion, 0.95),
            "p99": percentile(completion, 0.99),
        },
        "visible_chunk_gap_ms": {
            "n": len(gaps),
            "p50": percentile(gaps, 0.5),
            "p95": percentile(gaps, 0.95),
            "p99": percentile(gaps, 0.99),
        },
        "send_lag_ms_p95": percentile([row["send_lag_ms"] for row in records], 0.95),
        "allowed_cohort_requests_per_second_including_drain": len(allowed) / wall_duration,
        "terminal_reported_sampled_tokens": sampled_tokens,
        "terminal_reported_released_tokens": released_tokens,
        "requests_with_preemption_stats": len(preemptions),
        "observed_preempted_requests": sum(count > 0 for count in preemptions),
        "observed_preemptions": sum(preemptions),
        "requests_with_cache_stats": len(cache_hits),
        "observed_cache_hit_requests": sum(count > 0 for count in cache_hits),
        "observed_cached_prompt_tokens": sum(cache_hits),
        "visible_text_bytes": visible_bytes,
        "terminal_reported_released_tokens_per_second_including_drain": released_tokens
        / wall_duration,
        "visible_bytes_per_second_including_drain": visible_bytes / wall_duration,
        "mean_first_text_ms": statistics.mean(first) if first else None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.fail_on_error and any(
        row["outcome"] not in ("length", "stop", "eos", "stop_string", "block") for row in records
    ):
        raise SystemExit("one or more requests failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8101")
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rate", required=True, type=float)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--drain-timeout", type=float, default=180)
    parser.add_argument("--resource-interval", type=float, default=2)
    parser.add_argument("--client-keepalive-seconds", type=float, default=15)
    parser.add_argument("--client-fd-limit", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--threshold", type=float, default=0.7518286705017091)
    parser.add_argument("--buffer-tokens", type=int, default=1)
    parser.add_argument("--all-allow", action="store_true")
    parser.add_argument("--natural-eos", action="store_true")
    parser.add_argument("--force-token-id", type=int)
    parser.add_argument("--inject-block-rate", type=float, default=0)
    parser.add_argument("--inject-block-fraction", type=float, default=0.5)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()
    if (
        args.resource_interval <= 0
        or args.client_keepalive_seconds <= 0
        or args.client_fd_limit <= 0
    ):
        parser.error("resource, client keepalive, and file-descriptor limits must be positive")
    if not 0 <= args.inject_block_rate <= 1 or not 0 <= args.inject_block_fraction <= 1:
        parser.error("injected block rate and position fraction must be between 0 and 1")
    if args.inject_block_rate and not args.all_allow:
        parser.error("injected blocks require all-allow score validation")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
