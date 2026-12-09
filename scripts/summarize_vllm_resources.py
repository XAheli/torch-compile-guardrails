#!/usr/bin/env python
"""Summarize sampled GPU and container resources for a serving window."""

import argparse
import json
import statistics
from contextlib import suppress
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--clock-offset-seconds", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [json.loads(line) for line in args.samples.read_text().splitlines() if line]
    window = "whole session"
    if args.summary:
        summary = json.loads(args.summary.read_text())
        start = summary["measurement_start_unix_s"] + args.clock_offset_seconds
        end = start + summary["measurement_seconds"]
        rows = [row for row in rows if start <= row["unix_time_s"] <= end]
        window = "arrival window"
    if not rows:
        raise ValueError("no resource samples in selected window")

    def numeric(index):
        result = []
        for row in rows:
            with suppress(ValueError, IndexError, TypeError):
                result.append(float(row["gpu"][index]))
        return result

    def stats(values):
        if not values:
            return None
        return {"min": min(values), "median": statistics.median(values), "max": max(values)}

    def trend(get_value):
        points = []
        for row in rows:
            with suppress(ValueError, IndexError, TypeError, KeyError):
                points.append((float(row["monotonic_s"]), float(get_value(row))))
        if len(points) < 3:
            return None
        count = max(1, len(points) // 10)
        first = statistics.median(value for _, value in points[:count])
        last = statistics.median(value for _, value in points[-count:])
        mean_time = statistics.mean(time for time, _ in points)
        mean_value = statistics.mean(value for _, value in points)
        denominator = sum((time - mean_time) ** 2 for time, _ in points)
        slope = (
            sum((time - mean_time) * (value - mean_value) for time, value in points)
            / denominator
            * 3600
            if denominator
            else None
        )
        return {
            "first_decile_median": first,
            "last_decile_median": last,
            "change": last - first,
            "linear_slope_per_hour": slope,
        }

    def cpu_stat(row):
        result = {}
        for line in (row.get("cgroup_cpu_stat") or "").splitlines():
            key, value = line.split()
            result[key] = int(value)
        return result

    first, last = cpu_stat(rows[0]), cpu_stat(rows[-1])
    cpu_delta = {key: last[key] - value for key, value in first.items() if key in last}
    sample_span = rows[-1]["monotonic_s"] - rows[0]["monotonic_s"]
    memory = [int(row["cgroup_memory_current"]) for row in rows if row.get("cgroup_memory_current")]
    rss = [row["process_rss_bytes"] for row in rows if row.get("process_rss_bytes") is not None]
    fds = [
        row["open_file_descriptors"] for row in rows if row.get("open_file_descriptors") is not None
    ]
    first_cpu = rows[0].get("process_cpu_seconds")
    last_cpu = rows[-1].get("process_cpu_seconds")
    report = {
        "window": window,
        "samples": len(rows),
        "first_unix_s": rows[0]["unix_time_s"],
        "last_unix_s": rows[-1]["unix_time_s"],
        "gpu_utilization_percent": stats(numeric(1)),
        "gpu_memory_mib": stats(numeric(2)),
        "gpu_power_w": stats(numeric(3)),
        "gpu_clock_mhz": stats(numeric(4)),
        "gpu_temperature_c": stats(numeric(5)),
        "cgroup_memory_bytes": stats(memory),
        "process_rss_bytes": stats(rss),
        "open_file_descriptors": stats(fds),
        "trends": {
            "gpu_memory_mib": trend(lambda row: row["gpu"][2]),
            "cgroup_memory_bytes": trend(lambda row: row["cgroup_memory_current"]),
            "process_rss_bytes": trend(lambda row: row["process_rss_bytes"]),
            "open_file_descriptors": trend(lambda row: row["open_file_descriptors"]),
        },
        "trend_note": "Trends describe the sampled window; they do not by themselves establish a leak.",
        "process_cpu_seconds": last_cpu - first_cpu
        if first_cpu is not None and last_cpu is not None
        else None,
        "cgroup_cpu_delta": cpu_delta,
        "mean_cgroup_cpu_cores": (
            cpu_delta["usage_usec"] / 1_000_000 / sample_span
            if sample_span > 0 and "usage_usec" in cpu_delta
            else None
        ),
        "throttled_period_fraction": (
            cpu_delta.get("nr_throttled", 0) / cpu_delta["nr_periods"]
            if cpu_delta.get("nr_periods", 0) > 0
            else None
        ),
        "cpu_max": rows[-1].get("cgroup_cpu_max"),
        "nvidia_smi_failures": sum(row["nvidia_smi_status"] not in (None, 0) for row in rows),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
