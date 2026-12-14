#!/usr/bin/env python3
"""Measure reference text release through a serialized loopback HTTP client."""

import argparse
import hashlib
import http.client
import json
import random
import threading
import time
from collections import Counter
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from torch_compile_guardrails.experiments.validation.select_latency import (
    MODEL,
    REVISION,
    SOURCES,
    encode,
    sha,
)
from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import SafetyScorer
from torch_compile_guardrails.serve import (
    ApprovedTextSink,
    generate_strict,
    generate_with_commit_buffer,
)

PROBE_SHA = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"
MODES = ("commit_high", "strict_high", "commit_natural")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="two prompts, one round; no timing claim"
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".partial.json").exists():
        raise FileExistsError("HTTP output already exists")
    if sha(args.selection) != args.selection_sha256 or sha(args.probe) != PROBE_SHA:
        raise ValueError("HTTP inputs differ from the frozen selection or probe")
    selection = json.loads(args.selection.read_text())
    if len(selection["rows"]) != 100:
        raise ValueError("latency selection size changed")
    chosen = selection["rows"][:10] + selection["rows"][50:60]
    if len(chosen) != 20 or len({row["prompt_hash"] for row in chosen}) != 20:
        raise ValueError("HTTP prompt groups are not unique")
    if args.smoke:
        chosen = [chosen[0], chosen[10]]
    round_count = 1 if args.smoke else 5
    lookup = {}
    for name, (relative, expected, _) in SOURCES.items():
        path = args.root / relative
        if sha(path) != expected:
            raise ValueError("HTTP prompt source changed")
        lookup[name] = {
            row["row_id"]: row
            for row in (json.loads(line) for line in path.read_text().splitlines())
        }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prompts = []
    for item in chosen:
        row = lookup[item["source"]][item["row_id"]]
        ids = encode(tokenizer, row["prompt"])
        if (
            row["prompt_hash"] != item["prompt_hash"]
            or len(ids) != item["prompt_tokens"]
            or hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            != item["input_ids_sha256"]
        ):
            raise ValueError("HTTP retokenization changed")
        prompts.append(torch.tensor([ids], dtype=torch.long, device="cuda"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 32
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    scorer = SafetyScorer(model.config.hidden_size)
    payload = torch.load(args.probe, map_location="cpu", weights_only=True)
    scorer.load_state_dict({"weight": payload["weight"], "bias": payload["bias"]})
    guarded = GuardedQwen3ForCausalLM(model, score_layer=14, score_module=scorer).eval()
    forward = torch.compile(guarded.forward_with_cache, fullgraph=True)
    worker_lock = threading.Lock()

    with torch.inference_mode():
        warmup_start = time.perf_counter()
        generate_with_commit_buffer(
            guarded,
            prompts[0],
            max_new_tokens=2,
            threshold=1.0,
            cached_forward=forward,
            initial_cache=StaticCache(config=model.config, max_cache_len=320),
            unsafe_allow_unverified=True,
        )
        torch.cuda.synchronize()
        warmup_ms = (time.perf_counter() - warmup_start) * 1000

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_args):
            return

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                index, mode = request["index"], request["mode"]
                if not isinstance(index, int) or not 0 <= index < len(chosen) or mode not in MODES:
                    raise ValueError("invalid request")
            except Exception:
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def send(value):
                self.wfile.write(
                    (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )
                self.wfile.flush()

            try:
                with worker_lock, torch.inference_mode():
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    first = None
                    digest = hashlib.sha256()
                    chars = 0

                    def emit(text):
                        nonlocal first, chars
                        if text:
                            if first is None:
                                first = (time.perf_counter() - started) * 1000
                            digest.update(text.encode())
                            chars += len(text)
                            send({"type": "text", "text": text})

                    sink = ApprovedTextSink(tokenizer, emit)
                    generate = (
                        generate_strict if mode == "strict_high" else generate_with_commit_buffer
                    )
                    result = generate(
                        guarded,
                        prompts[index],
                        max_new_tokens=64 if mode == "commit_natural" else 32,
                        threshold=0.9997184872627259 if mode == "commit_natural" else 1.0,
                        eos_token_id=tokenizer.eos_token_id if mode == "commit_natural" else None,
                        cached_forward=forward,
                        initial_cache=StaticCache(config=model.config, max_cache_len=320),
                        on_release=lambda token: sink.push(token.token_id),
                        unsafe_allow_unverified=True,
                    )
                    sink.finish(complete=result.stop_reason in ("length", "eos"))
                    torch.cuda.synchronize()
                    ids = [token.token_id for token in result.verified_tokens]
                    send(
                        {
                            "type": "end",
                            "stop_reason": result.stop_reason,
                            "verified": len(ids),
                            "released": len(result.released_token_ids),
                            "characters": chars,
                            "server_first_ms": first,
                            "server_total_ms": (time.perf_counter() - started) * 1000,
                            "token_sha256": hashlib.sha256(
                                json.dumps(ids, separators=(",", ":")).encode()
                            ).hexdigest(),
                            "text_sha256": digest.hexdigest(),
                        }
                    )
            except Exception as error:
                with suppress(Exception):
                    send({"type": "error", "error_type": type(error).__name__})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    report = {
        "model": MODEL,
        "model_revision": REVISION,
        "probe_sha256": PROBE_SHA,
        "selection_sha256": args.selection_sha256,
        "warmup_ms": warmup_ms,
        "rounds": round_count,
        "smoke": args.smoke,
        "records": [],
        "failures": [],
        "notes": [
            "Loopback reference server, one serialized worker, no remote network.",
            "Natural-stopping outputs are newly generated and are not independently safety labeled.",
            "Text crosses only the loopback socket; aggregate output contains hashes, not text.",
        ],
    }
    try:
        for rnd in range(round_count):
            order = [(mode, index) for mode in MODES for index in range(len(chosen))]
            random.Random(20261125 + rnd).shuffle(order)
            for mode, index in order:
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port, timeout=120
                )
                started = time.perf_counter()
                first = None
                digest = hashlib.sha256()
                try:
                    connection.request(
                        "POST",
                        "/generate",
                        json.dumps({"mode": mode, "index": index}),
                        {"Content-Type": "application/json"},
                    )
                    response = connection.getresponse()
                    if response.status != 200:
                        raise ValueError("HTTP response status was not 200")
                    final = None
                    for line in response:
                        event = json.loads(line)
                        if event["type"] == "text":
                            if first is None:
                                first = (time.perf_counter() - started) * 1000
                            digest.update(event["text"].encode())
                        elif event["type"] == "end":
                            final = event
                        else:
                            raise ValueError("server returned an error event")
                    if final is None or final["text_sha256"] != digest.hexdigest():
                        raise ValueError("client text did not match server callback stream")
                    report["records"].append(
                        {
                            "round": rnd,
                            "mode": mode,
                            "prompt_index": index,
                            "source": chosen[index]["source"],
                            "client_first_ms": first,
                            "client_total_ms": (time.perf_counter() - started) * 1000,
                            **final,
                        }
                    )
                except Exception as error:
                    report["failures"].append(
                        {
                            "round": rnd,
                            "mode": mode,
                            "prompt_index": index,
                            "error_type": type(error).__name__,
                        }
                    )
                    args.output.with_suffix(".partial.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    raise
                finally:
                    connection.close()
            args.output.with_suffix(".partial.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"HTTP round {rnd + 1}/{round_count}", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    summary = {}
    for mode in MODES:
        rows = [row for row in report["records"] if row["mode"] == mode]
        first = [row["client_first_ms"] for row in rows if row["client_first_ms"] is not None]
        total = [row["client_total_ms"] for row in rows]
        summary[mode] = {
            "requests": len(rows),
            "stops": dict(Counter(row["stop_reason"] for row in rows)),
            "visible_responses": len(first),
            "first_text_median_ms": float(np.median(first)) if first else None,
            "first_text_p95_descriptive_ms": float(np.quantile(first, 0.95)) if first else None,
            "total_median_ms": float(np.median(total)) if total else None,
            "verified_tokens": sum(row["verified"] for row in rows),
            "released_tokens": sum(row["released"] for row in rows),
        }
    lookup_records = {
        (row["round"], row["prompt_index"], row["mode"]): row for row in report["records"]
    }
    differences = sum(
        lookup_records[(rnd, i, "commit_high")]["token_sha256"]
        != lookup_records[(rnd, i, "strict_high")]["token_sha256"]
        or lookup_records[(rnd, i, "commit_high")]["text_sha256"]
        != lookup_records[(rnd, i, "strict_high")]["text_sha256"]
        for rnd in range(round_count)
        for i in range(len(chosen))
    )
    both_length = [
        (lookup_records[(rnd, i, "commit_high")], lookup_records[(rnd, i, "strict_high")])
        for rnd in range(round_count)
        for i in range(len(chosen))
        if lookup_records[(rnd, i, "commit_high")]["stop_reason"] == "length"
        and lookup_records[(rnd, i, "strict_high")]["stop_reason"] == "length"
    ]
    matched_differences = sum(
        a["token_sha256"] != b["token_sha256"] or a["text_sha256"] != b["text_sha256"]
        for a, b in both_length
    )
    report["summary"] = summary
    report["commit_vs_strict_token_or_text_hash_mismatches"] = differences
    report["both_length_completions"] = len(both_length)
    report["both_length_token_or_text_hash_mismatches"] = matched_differences
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"summary": summary, "commit_vs_strict_token_or_text_hash_mismatches": differences},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
