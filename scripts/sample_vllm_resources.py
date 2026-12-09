#!/usr/bin/env python
"""Sample GPU and container resources while a specified server is alive."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path


def alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if args.interval <= 0:
        raise ValueError("sampling interval must be positive")
    query = "uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu"
    with args.output.open("x") as out:
        while alive(args.pid):
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            )
            values = next(csv.reader(result.stdout.splitlines()), [])
            try:
                server_fds = len(list(Path(f"/proc/{args.pid}/fd").iterdir()))
            except OSError:
                server_fds = None
            sample = {
                "unix_time_s": time.time(),
                "monotonic_s": time.monotonic(),
                "gpu": values,
                "nvidia_smi_status": result.returncode,
                "open_file_descriptors": server_fds,
                "cgroup_cpu_stat": read_text("/sys/fs/cgroup/cpu.stat"),
                "cgroup_cpu_max": read_text("/sys/fs/cgroup/cpu.max"),
                "cgroup_memory_current": read_text("/sys/fs/cgroup/memory.current"),
            }
            out.write(json.dumps(sample, separators=(",", ":")) + "\n")
            out.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
