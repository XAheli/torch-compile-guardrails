#!/usr/bin/env python
"""Hold an HTTP reader, then verify transport pause and approved output."""

import argparse
import hashlib
import http.client
import json
import math
import socket
import time
from pathlib import Path


def receive(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    workload = [json.loads(line) for line in args.workload.read_text().splitlines() if line]
    prompt = next(
        row["prompt_token_ids"][: args.prompt_tokens]
        for row in workload
        if len(row["prompt_token_ids"]) >= args.prompt_tokens
    )
    body = json.dumps(
        {
            "prompt_token_ids": prompt,
            "max_tokens": args.max_tokens,
            "all_allow": True,
            "audit": True,
            "force_token_id": args.force_token_id,
        },
        separators=(",", ":"),
    ).encode()
    args.output.mkdir(parents=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.settimeout(args.timeout)
        sock.connect((args.host, args.port))
        local_address = sock.getsockname()
        request = (
            f"POST /generate HTTP/1.1\r\nHost: {args.host}:{args.port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode() + body
        sock.sendall(request)
        start = time.time()
        time.sleep(args.hold_seconds)
        resumed = time.time()
        response = http.client.HTTPResponse(sock)
        response.begin()
        data = response.read()
        completed = time.time()
        metadata = {
            "client_address": local_address,
            "requested_receive_buffer": 4096,
            "actual_receive_buffer": sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
            "hold_started_unix_s": start,
            "reading_resumed_unix_s": resumed,
            "completed_unix_s": completed,
            "status": response.status,
            "prompt_ids": prompt,
            "max_tokens": args.max_tokens,
            "response_sha256": hashlib.sha256(data).hexdigest(),
        }
    (args.output / "response.jsonl").write_bytes(data)
    (args.output / "client.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if response.status != 200:
        raise ValueError(f"HTTP status {response.status}")
    print(
        json.dumps({key: value for key, value in metadata.items() if key != "prompt_ids"}, indent=2)
    )


def verify(args):
    from transformers import AutoTokenizer

    from torch_compile_guardrails.integrations.vllm.alignment import ScoreAlignment

    metadata = json.loads((args.output / "client.json").read_text())
    data = (args.output / "response.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata["response_sha256"]:
        raise ValueError("response checksum mismatch")
    events = [json.loads(line) for line in data.splitlines() if line]
    ends = [event for event in events if event.get("type") == "end"]
    if (
        metadata["status"] != 200
        or len(ends) != 1
        or events[-1] != ends[0]
        or any(event.get("type") not in ("text", "end") for event in events)
    ):
        raise ValueError("response contains an error or invalid terminal event")
    end = ends[0]
    tokens = end["token_ids"]
    packets = [tuple(packet) for packet in end["score_packets"]]
    scores = ScoreAlignment(metadata["prompt_ids"]).update(tokens, packets)
    released = end["released_token_ids"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    expected_text = tokenizer.decode(
        released, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).split("\ufffd", 1)[0]
    actual_text = "".join(event["text"] for event in events if event.get("type") == "text")
    if (
        end["status"] != "length"
        or len(tokens) != metadata["max_tokens"] + 1
        or len(scores) != metadata["max_tokens"]
        or released != tokens[:-1]
        or end["approved_token_ids"] != released
        or end["discarded_unscored"] != 0
        or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores)
        or actual_text != expected_text
    ):
        raise ValueError("score, token, or client text coverage mismatch")
    pauses = []
    for line in args.server_log.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            event.get("event") == "test_transport_paused"
            and event.get("peer") == metadata["client_address"]
            and metadata["hold_started_unix_s"] + 1
            <= event["unix_time_s"]
            <= metadata["reading_resumed_unix_s"] - 1
        ):
            pauses.append(event)
    if not pauses:
        raise ValueError("no matching server transport pause during the read hold")
    report = {
        "status": "passed",
        "held_seconds": metadata["reading_resumed_unix_s"] - metadata["hold_started_unix_s"],
        "delivered_tokens": len(released),
        "score_positions": len(scores),
        "visible_text_bytes": len(actual_text.encode()),
        "matching_transport_pauses": pauses,
        "response_sha256": metadata["response_sha256"],
        "note": "The test uses intentionally reduced socket and transport buffers.",
    }
    path = args.output / "verification.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("receive", "verify"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--force-token-id", type=int, default=32)
    parser.add_argument("--hold-seconds", type=float, default=30)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if args.mode == "receive":
        if (
            not args.host
            or not args.workload
            or args.prompt_tokens <= 0
            or args.max_tokens <= 0
            or args.hold_seconds < 3
            or args.timeout <= 0
        ):
            parser.error("receive requires a host, workload, valid lengths and hold interval")
        receive(args)
    else:
        if not args.server_log or not args.model:
            parser.error("verify requires a server log and model")
        verify(args)


if __name__ == "__main__":
    main()
