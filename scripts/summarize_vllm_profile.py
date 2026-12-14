#!/usr/bin/env python
"""Summarize event counts from a vLLM PyTorch Chrome trace."""

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    categories = collections.Counter(event.get("cat") for event in events)
    totals = {}
    tracked_runtime = collections.Counter()
    copies = collections.Counter()
    for event in events:
        category = event.get("cat")
        name = str(event.get("name", ""))
        if category in ("cuda_runtime", "cuda_driver"):
            for label, pattern in (
                ("graph_launch", r"(?:cuda|cu)graphlaunch"),
                ("device_synchronize", r"(?:cuda|cu)devicesynchronize"),
                ("stream_synchronize", r"(?:cuda|cu)streamsynchronize"),
                ("memcpy_async", r"(?:cuda|cu)memcpy.*async"),
            ):
                if re.search(pattern, name, re.I):
                    tracked_runtime[label] += 1
        if category == "gpu_memcpy":
            if re.search(r"dtoh|d2h|device.?to.?host|device\s*->\s*host", name, re.I):
                copies["device_to_host"] += 1
            elif re.search(r"htod|h2d|host.?to.?device|host\s*->\s*device", name, re.I):
                copies["host_to_device"] += 1
            else:
                copies["other_or_unidentified"] += 1
        if category not in ("kernel", "gpu_memcpy", "cuda_runtime", "cuda_driver", "cpu_op"):
            continue
        key = (category, name)
        summary = totals.setdefault(key, {"count": 0, "duration_us": 0.0})
        summary["count"] += 1
        summary["duration_us"] += event.get("dur", 0.0)
    top = {}
    for category in ("kernel", "gpu_memcpy", "cuda_runtime", "cuda_driver", "cpu_op"):
        rows = [
            {"name": name, **summary} for (cat, name), summary in totals.items() if cat == category
        ]
        top[category] = sorted(rows, key=lambda row: row["duration_us"], reverse=True)[:30]
    result = {
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "event_count": len(events),
        "categories": {str(key): value for key, value in categories.items()},
        "tracked_runtime_event_counts": dict(tracked_runtime),
        "gpu_copy_event_counts": dict(copies),
        "top_events_by_summed_duration": top,
        "note": "Event durations may overlap and are not end-to-end latency.",
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"event_count": len(events), "categories": result["categories"]}, indent=2))


if __name__ == "__main__":
    main()
