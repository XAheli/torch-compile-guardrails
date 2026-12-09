#!/usr/bin/env python
"""Run isolated, sequential vLLM sessions with a separate OpenShift client."""

import argparse
import json
import math
import random
import shlex
import subprocess
import time
import uuid
from pathlib import Path

CONDITIONS = {
    "stock": (False, "immediate", False, False),
    "patch": (True, "immediate", False, False),
    "consume": (True, "consume", False, False),
    "compute": (True, "compute", True, False),
    "observe": (True, "observe", True, True),
    "strict": (True, "strict", True, True),
    "head-eager": (True, "strict", True, True),
    "packed": (True, "strict", True, True),
    "select-rows": (True, "strict", True, True),
}

IDLE_CHECK_CODE = """import json,sys,time,urllib.error,urllib.request
url,timeout=sys.argv[1],float(sys.argv[2]); deadline=time.monotonic()+timeout; stable=0; samples=0
while time.monotonic()<deadline:
 try:
  with urllib.request.urlopen(url,timeout=2) as response: data=json.load(response)
  samples+=1; stable=stable+1 if data.get('unfinished_requests')==0 else 0
  if stable>=3:
   print(json.dumps({'event':'idle_before_rate','samples':samples,'unix_time_s':time.time()})); sys.exit(0)
 except (OSError,ValueError,urllib.error.URLError): stable=0
 time.sleep(1)
raise SystemExit('engine did not reach a stable idle state')
"""


def command_timeout(command, args):
    """Bound stalled exec connections without shortening workload windows."""
    if any(str(value).endswith("audit_vllm_stream.py") for value in command):
        batches = math.ceil(args.audit_requests / args.audit_concurrency)
        return max(300, batches * args.audit_timeout + 120)
    if any(str(value).endswith("bench_vllm_stream.py") for value in command):
        duration = float(command[command.index("--duration") + 1])
        return max(300, 2 * duration + 300)
    return 900


def condition_order(conditions, seed, session):
    order = list(conditions)
    random.Random(seed).shuffle(order)
    rotation = session % len(order)
    order = order[rotation:] + order[:rotation]
    if (session // len(order)) % 2:
        order.reverse()
    return order


def audit_workload_options(workload, prompt_lengths):
    options = ["--workload", workload]
    if prompt_lengths:
        options += ["--prompt-lengths", *(str(length) for length in prompt_lengths)]
    return options


def remote_exec_with_marker(
    oc, pod, command, timeout, *, probe_after=None, poll_interval=5, marker_dir="/tmp", **kwargs
):
    marker = f"{marker_dir}/guardrails-exec-{uuid.uuid4().hex}.status"
    shell = (
        'marker="$1"; shift; printf "%s\\n" "$$" > "$marker.pid"; rc=0; "$@" || rc=$?; '
        'printf "%s\\n" "$rc" > "$marker.tmp"; mv "$marker.tmp" "$marker"; exit "$rc"'
    )
    argv = oc + ["exec", pod, "--", "bash", "-c", shell, "guardrails-exec", marker, *command]
    proc = subprocess.Popen(argv, **kwargs)
    started = time.monotonic()
    if probe_after is None:
        if any(str(value).endswith("bench_vllm_stream.py") for value in command):
            probe_after = float(command[command.index("--duration") + 1]) + 15
        else:
            probe_after = 30
    next_probe = started + probe_after
    completed = False
    local_exit = None

    def read_marker():
        try:
            result = subprocess.run(
                oc + ["exec", pod, "--", "cat", marker], capture_output=True, text=True, timeout=8
            )
        except subprocess.TimeoutExpired:
            return None
        value = result.stdout.strip()
        if result.returncode == 0 and value.isdigit() and int(value) <= 255:
            return int(value)
        return None

    def abort_remote():
        code = (
            "import os,pathlib,signal,sys\n"
            "marker=sys.argv[1]; p=pathlib.Path(marker+'.pid')\n"
            "if not p.exists(): sys.exit(0)\n"
            "pid=int(p.read_text()); cmd=pathlib.Path(f'/proc/{pid}/cmdline')\n"
            "if not cmd.exists() or marker.encode() not in cmd.read_bytes(): sys.exit(0)\n"
            "todo=[pid]; all_pids=[]\n"
            "while todo:\n"
            " n=todo.pop(); all_pids.append(n); c=pathlib.Path(f'/proc/{n}/task/{n}/children')\n"
            " if c.exists(): todo.extend(map(int,c.read_text().split()))\n"
            "for n in reversed(all_pids):\n"
            " try: os.kill(n,signal.SIGTERM)\n"
            " except ProcessLookupError: pass\n"
        )
        try:
            result = subprocess.run(
                oc + ["exec", pod, "--", "python", "-c", code, marker],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            if result.returncode:
                print(f"could not confirm remote exec cleanup on {pod}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"remote exec cleanup timed out on {pod}", flush=True)

    try:
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, timeout)
            if local_exit is None:
                try:
                    local_exit = proc.wait(timeout=min(poll_interval, remaining))
                    if local_exit:
                        remote_code = read_marker()
                        if remote_code is None:
                            raise subprocess.CalledProcessError(local_exit, argv)
                        completed = True
                        if remote_code:
                            raise subprocess.CalledProcessError(remote_code, argv)
                        print(f"recovered remote exec status on {pod} after disconnect", flush=True)
                        return subprocess.CompletedProcess(argv, 0)
                    next_probe = min(next_probe, time.monotonic())
                except subprocess.TimeoutExpired:
                    pass
            else:
                time.sleep(min(poll_interval, remaining))
            if time.monotonic() < next_probe:
                continue
            next_probe = time.monotonic() + (poll_interval if local_exit is not None else 15)
            code = read_marker()
            if code is not None:
                completed = True
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                print(f"confirmed remote exec on {pod} from status marker", flush=True)
                if code:
                    raise subprocess.CalledProcessError(code, argv)
                return subprocess.CompletedProcess(argv, code)
    finally:
        if not completed:
            abort_remote()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--gpu-pod", required=True)
    parser.add_argument("--client-pod", required=True)
    parser.add_argument("--gpu-address", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--repo-path")
    parser.add_argument("--engine-python", required=True)
    parser.add_argument("--engine-overlay", required=True)
    parser.add_argument("--client-python", default="python")
    parser.add_argument("--client-pythonpath", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument(
        "--head-backend",
        choices=("native", "custom_op", "triton_op", "external_cuda", "strided_cuda"),
        default="native",
    )
    parser.add_argument("--score-layer", type=int, default=20)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--num-gpu-blocks-override", type=int)
    parser.add_argument("--engine-stats", action="store_true")
    parser.add_argument("--cudagraph-metrics", action="store_true")
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local-logs", required=True, type=Path)
    parser.add_argument(
        "--conditions", nargs="+", choices=tuple(CONDITIONS), default=["stock", "strict"]
    )
    parser.add_argument("--rates", nargs="+", type=float, default=[1, 4, 8])
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--warmup", type=float, default=120)
    parser.add_argument("--warmup-check-script")
    parser.add_argument("--require-idle-before-rate", action="store_true")
    parser.add_argument("--idle-timeout-seconds", type=float, default=120)
    parser.add_argument("--min-free-gib", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--client-keepalive-seconds", type=float, default=15)
    parser.add_argument("--client-fd-limit", type=int, default=8192)
    parser.add_argument("--server-keepalive-seconds", type=int, default=5)
    parser.add_argument("--server-fd-limit", type=int, default=8192)
    parser.add_argument("--force-token-id", type=int)
    parser.add_argument("--enforce-threshold", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.7518286705017091)
    parser.add_argument("--buffer-tokens", type=int, default=1)
    parser.add_argument("--inject-block-rate", type=float, default=0)
    parser.add_argument("--inject-block-fraction", type=float, default=0.5)
    parser.add_argument("--natural-eos", action="store_true")
    parser.add_argument("--allow-request-errors", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--compilation-mode", type=int, choices=(0, 3))
    parser.add_argument(
        "--cudagraph-mode", choices=("NONE", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE")
    )
    parser.add_argument("--diagnostic-traces", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-duration", type=float, default=5)
    parser.add_argument("--cache-namespace", default="default")
    parser.add_argument("--fresh-compile-cache", action="store_true")
    parser.add_argument("--audit-requests", type=int, default=0)
    parser.add_argument("--audit-fault-repeats", type=int, default=0)
    parser.add_argument("--audit-fault-concurrency", type=int, default=1)
    parser.add_argument("--audit-concurrency", type=int, default=16)
    parser.add_argument("--audit-prompt-lengths", type=int, nargs="+")
    parser.add_argument("--audit-output-lengths", type=int, nargs="+")
    parser.add_argument("--audit-timeout", type=float, default=120)
    parser.add_argument("--audit-slow-read-seconds", type=float, default=0)
    parser.add_argument("--audit-policy-lockdown", action="store_true")
    args = parser.parse_args()
    if not args.cache_namespace or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in args.cache_namespace
    ):
        parser.error("cache namespace must contain only letters, digits, hyphens, or underscores")
    if (
        args.sessions < 1
        or args.duration <= 0
        or args.warmup <= 0
        or args.idle_timeout_seconds <= 3
        or args.profile_duration <= 0
        or args.audit_concurrency <= 0
        or args.audit_requests < 0
        or args.audit_fault_repeats < 0
        or args.audit_fault_concurrency <= 0
        or args.audit_slow_read_seconds < 0
        or args.audit_timeout <= 0
        or args.client_keepalive_seconds <= 0
        or args.client_fd_limit <= 0
        or args.server_keepalive_seconds <= 0
        or args.server_fd_limit <= 0
        or (args.num_gpu_blocks_override is not None and args.num_gpu_blocks_override <= 0)
        or any(length <= 0 for length in args.audit_prompt_lengths or [])
        or any(length <= 0 for length in args.audit_output_lengths or [])
        or any(r <= 0 for r in args.rates)
    ):
        parser.error("sessions, durations, and rates must be positive")
    if args.audit_policy_lockdown and (
        not args.enforce_threshold
        or args.force_token_id is not None
        or args.audit_requests
        or args.audit_fault_repeats
        or args.profile_only
    ):
        parser.error("policy lockdown audit requires enforced threshold and no test controls")
    if (args.audit_requests or args.audit_fault_repeats) and args.enforce_threshold:
        parser.error("coverage audits use all-allow mode; run enforcing measurements separately")
    if (args.audit_fault_repeats or args.audit_policy_lockdown) and "strict" not in args.conditions:
        parser.error("fault and policy audits require the strict condition")
    if args.audit_requests and not any(
        CONDITIONS[c][2] and CONDITIONS[c][3] for c in args.conditions
    ):
        parser.error("coverage audits require a condition that observes scores")
    if (
        args.audit_prompt_lengths or args.audit_output_lengths or args.audit_slow_read_seconds
    ) and not args.audit_requests:
        parser.error("audit prompt lengths and read delay require a coverage audit")
    if args.cudagraph_metrics and not args.engine_stats:
        parser.error("CUDA graph metrics require engine stats")
    if not 0 <= args.inject_block_rate <= 1 or not 0 <= args.inject_block_fraction <= 1:
        parser.error("injected block rate and position fraction must be between 0 and 1")
    if args.inject_block_rate and (
        args.enforce_threshold
        or any(not (CONDITIONS[c][2] and CONDITIONS[c][3]) for c in args.conditions)
    ):
        parser.error("injected blocks require observed all-allow guardrail conditions")
    args.local_logs.mkdir(parents=True, exist_ok=False)
    oc = ["oc", f"--context={args.context}", "-n", args.namespace]
    repo = args.repo_path or f"{args.workspace}/torch-compile-guardrails"
    script = f"{repo}/scripts/bench_vllm_stream.py"
    url = f"http://{args.gpu_address}:{args.port}"

    def call(pod, *command, **kwargs):
        return remote_exec_with_marker(oc, pod, command, command_timeout(command, args), **kwargs)

    # Refuse to disturb an already serving process or an existing result set.
    check_port = (
        "import socket,sys; "
        f"address=({args.gpu_address!r},{args.port}); "
        "\ntry: socket.create_connection(address,timeout=2).close(); sys.exit(1)"
        "\nexcept OSError: pass"
    )
    call(args.client_pod, args.client_python, "-c", check_port)
    call(args.gpu_pod, "mkdir", args.output)
    (args.local_logs / "campaign.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )
    for session in range(args.sessions):
        order = condition_order(args.conditions, args.seed, session)
        for condition in order:
            call(
                args.gpu_pod,
                "python",
                "-c",
                "import shutil,sys; free=shutil.disk_usage(sys.argv[1]).free; "
                "sys.exit(0 if free >= float(sys.argv[2]) * 2**30 else 1)",
                args.workspace,
                str(args.min_free_gib),
            )
            overlay, mode, head, observe = CONDITIONS[condition]
            name = f"session-{session}-{condition}"
            remote_dir = f"{args.output}/{name}"
            call(args.gpu_pod, "mkdir", remote_dir)
            pidfile = f"/tmp/guardrails-campaign-{uuid.uuid4().hex}.pid"
            pythonpath = f"{args.engine_overlay}:{repo}/src" if overlay else f"{repo}/src"
            env = {
                "PYTHONPATH": pythonpath,
                "GUARDRAILS_VLLM": "1" if head else "0",
                "GUARDRAILS_OBSERVE": "1" if observe else "0",
                "GUARDRAILS_HEAD_EXECUTION": "eager" if condition == "head-eager" else "compiled",
                "GUARDRAILS_PACKED_COPY": "1" if condition == "packed" else "0",
                "GUARDRAILS_SELECT_ROWS": "1" if condition == "select-rows" else "0",
                "GUARDRAILS_SCORE_LAYER": str(args.score_layer),
                "GUARDRAILS_PROBE_PATH": args.probe,
                "GUARDRAILS_PROBE_SHA256": args.probe_sha256,
                "GUARDRAILS_HEAD_BACKEND": args.head_backend,
                "GUARDRAILS_MODEL_ID": args.model_id,
                "GUARDRAILS_MODEL_REVISION": args.model_revision,
                "VLLM_CACHE_ROOT": f"/tmp/guardrails-campaign-cache/{args.cache_namespace}/{condition}",
                "TORCHINDUCTOR_CACHE_DIR": f"/tmp/guardrails-campaign-inductor/{args.cache_namespace}/{condition}",
                "TRITON_CACHE_DIR": "/tmp/guardrails-vllm034-triton",
                "TORCH_EXTENSIONS_DIR": "/tmp/guardrails-vllm034-campaign-extensions",
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "MAX_JOBS": "2",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "VLLM_NO_USAGE_STATS": "1",
            }
            if args.fresh_compile_cache:
                suffix = f"-{session}-{uuid.uuid4().hex}"
                env["VLLM_CACHE_ROOT"] += suffix
                env["TORCHINDUCTOR_CACHE_DIR"] += suffix
            if args.diagnostic_traces:
                env["VLLM_CACHE_ROOT"] += f"-trace-{session}"
                env["TORCHINDUCTOR_CACHE_DIR"] += f"-trace-{session}"
                env["TORCH_LOGS"] = "graph_breaks,recompiles"
                env["TORCH_TRACE"] = remote_dir + "/torch-trace"
            command = [
                args.engine_python,
                "-m",
                "torch_compile_guardrails.integrations.vllm.server",
                "--mode",
                mode,
                "--model",
                args.model,
                "--host",
                "0.0.0.0",
                "--port",
                str(args.port),
                "--server-keepalive-seconds",
                str(args.server_keepalive_seconds),
                "--server-fd-limit",
                str(args.server_fd_limit),
                "--max-model-len",
                str(args.max_model_len),
                "--max-num-seqs",
                str(args.max_num_seqs),
                "--max-num-batched-tokens",
                str(args.max_num_batched_tokens),
                "--gpu-memory-utilization",
                str(args.gpu_memory_utilization),
                "--policy-threshold",
                str(args.threshold),
            ]
            if (
                args.profile_only
                or args.force_token_id is not None
                or (args.audit_requests and head and observe)
                or (args.audit_fault_repeats and condition == "strict")
                or args.inject_block_rate > 0
            ):
                command.append("--enable-test-controls")
            if not args.enforce_threshold and mode == "strict":
                command.append("--allow-all-override")
            if args.profile_only:
                command += ["--profile-dir", remote_dir + "/profile"]
            if args.enforce_eager:
                command.append("--enforce-eager")
            if args.num_gpu_blocks_override is not None:
                command += ["--num-gpu-blocks-override", str(args.num_gpu_blocks_override)]
            if args.engine_stats:
                command.append("--engine-stats")
            if args.cudagraph_metrics:
                command.append("--cudagraph-metrics")
            if args.prefix_caching:
                command.append("--prefix-caching")
            if not args.chunked_prefill:
                command.append("--no-chunked-prefill")
            if args.compilation_mode is not None:
                command += ["--compilation-mode", str(args.compilation_mode)]
            if args.cudagraph_mode is not None:
                command += ["--cudagraph-mode", args.cudagraph_mode]
            exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in env.items())
            shell = (
                "set -euo pipefail\n"
                f"source {shlex.quote(args.workspace + '/activate.sh')}\n"
                f"{exports}\n"
                f"printf '%s' \"$$\" > {shlex.quote(pidfile)}\n"
                f"{shlex.quote(args.engine_python)} {shlex.quote(repo + '/scripts/sample_vllm_resources.py')} "
                f'--pid "$$" --output {shlex.quote(remote_dir + "/resources.jsonl")} '
                "> /dev/null 2>&1 &\n"
                f"exec {shlex.join(command)} > {shlex.quote(remote_dir + '/server.log')} 2>&1"
            )
            proc = subprocess.Popen(oc + ["exec", args.gpu_pod, "--", "bash", "-lc", shell])
            print(f"starting {name}", flush=True)
            try:
                wait_code = (
                    "import time,urllib.request,sys\n"
                    f"url={url!r}+'/health'\n"
                    "for _ in range(240):\n"
                    " try:\n"
                    "  urllib.request.urlopen(url,timeout=2).close(); sys.exit(0)\n"
                    " except OSError: time.sleep(1)\n"
                    "sys.exit(1)\n"
                )
                call(args.client_pod, args.client_python, "-c", wait_code)
                if args.audit_policy_lockdown and session == 0 and condition == "strict":
                    call(
                        args.gpu_pod,
                        "env",
                        f"PYTHONPATH={repo}/src",
                        args.engine_python,
                        repo + "/scripts/audit_vllm_policy.py",
                        "--model",
                        args.model,
                        "--url",
                        f"http://127.0.0.1:{args.port}",
                        "--output",
                        remote_dir + "/policy-lockdown.json",
                    )
                if args.audit_requests and session == 0 and head and observe:
                    audit = [
                        "env",
                        f"PYTHONPATH={repo}/src",
                        args.engine_python,
                        repo + "/scripts/audit_vllm_stream.py",
                        "--model",
                        args.model,
                        "--url",
                        f"http://127.0.0.1:{args.port}",
                        "--requests",
                        str(args.audit_requests),
                        "--concurrency",
                        str(args.audit_concurrency),
                        "--timeout",
                        str(args.audit_timeout),
                        "--output",
                        remote_dir + "/audit.jsonl",
                    ]
                    if args.force_token_id is not None:
                        audit += ["--force-token-id", str(args.force_token_id)]
                    audit += audit_workload_options(args.workload, args.audit_prompt_lengths)
                    if args.audit_output_lengths:
                        audit += [
                            "--output-lengths",
                            *(str(length) for length in args.audit_output_lengths),
                        ]
                    if args.audit_slow_read_seconds:
                        audit += ["--slow-read-seconds", str(args.audit_slow_read_seconds)]
                    call(args.gpu_pod, *audit)
                if args.audit_fault_repeats and session == 0 and condition == "strict":
                    call(
                        args.gpu_pod,
                        "env",
                        f"PYTHONPATH={repo}/src",
                        args.engine_python,
                        repo + "/scripts/audit_vllm_faults.py",
                        "--model",
                        args.model,
                        "--url",
                        f"http://127.0.0.1:{args.port}",
                        "--repeats",
                        str(args.audit_fault_repeats),
                        "--concurrency",
                        str(args.audit_fault_concurrency),
                        "--output",
                        remote_dir + "/fault-audit.jsonl",
                    )
                base = [
                    "env",
                    f"PYTHONPATH={args.client_pythonpath}",
                    args.client_python,
                    script,
                    "--url",
                    url,
                    "--workload",
                    args.workload,
                    "--seed",
                    str(args.seed + session),
                    "--threshold",
                    str(args.threshold),
                    "--buffer-tokens",
                    str(args.buffer_tokens),
                    "--client-keepalive-seconds",
                    str(args.client_keepalive_seconds),
                    "--client-fd-limit",
                    str(args.client_fd_limit),
                ]
                if not args.allow_request_errors:
                    base.append("--fail-on-error")
                if not args.enforce_threshold:
                    base.append("--all-allow")
                if args.natural_eos:
                    base.append("--natural-eos")
                if args.force_token_id is not None:
                    base += ["--force-token-id", str(args.force_token_id)]
                if args.inject_block_rate:
                    base += [
                        "--inject-block-rate",
                        str(args.inject_block_rate),
                        "--inject-block-fraction",
                        str(args.inject_block_fraction),
                    ]
                call(
                    args.client_pod,
                    *base,
                    "--rate",
                    "1",
                    "--duration",
                    str(args.warmup),
                    "--output",
                    remote_dir + "/warmup",
                    stdout=subprocess.DEVNULL,
                )
                if args.warmup_check_script:
                    call(
                        args.client_pod,
                        args.client_python,
                        args.warmup_check_script,
                        "--workload",
                        args.workload,
                        "--warmup",
                        remote_dir + "/warmup",
                        "--minimum-duration",
                        str(args.warmup),
                        "--output",
                        remote_dir + "/warmup/coverage.json",
                    )
                if args.profile_only:
                    post_code = (
                        "import sys,urllib.request; "
                        "req=urllib.request.Request(sys.argv[1],data=b'',method='POST'); "
                        "urllib.request.urlopen(req,timeout=30).close()"
                    )
                    call(
                        args.client_pod, args.client_python, "-c", post_code, url + "/profile/start"
                    )
                    try:
                        call(
                            args.client_pod,
                            *base,
                            "--rate",
                            str(args.rates[0]),
                            "--duration",
                            str(args.profile_duration),
                            "--output",
                            remote_dir + "/profile-workload",
                        )
                    finally:
                        call(
                            args.client_pod,
                            args.client_python,
                            "-c",
                            post_code,
                            url + "/profile/stop",
                        )
                    continue
                for rate in args.rates:
                    if args.require_idle_before_rate:
                        call(
                            args.client_pod,
                            args.client_python,
                            "-c",
                            IDLE_CHECK_CODE,
                            url + "/health",
                            str(args.idle_timeout_seconds),
                        )
                    print(f"measuring {name} at {rate:g} requests/s", flush=True)
                    with (args.local_logs / f"{name}-rate-{rate:g}.log").open("w") as log:
                        call(
                            args.client_pod,
                            *base,
                            "--rate",
                            str(rate),
                            "--duration",
                            str(args.duration),
                            "--output",
                            f"{remote_dir}/rate-{rate:g}",
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
            finally:
                kill_code = (
                    "import os,pathlib,signal,sys\n"
                    "p=pathlib.Path(sys.argv[1])\n"
                    "if p.exists():\n"
                    " pid=int(p.read_text()); cmd=pathlib.Path(f'/proc/{pid}/cmdline')\n"
                    " if cmd.exists() and b'torch_compile_guardrails.integrations.vllm.server' in cmd.read_bytes():\n"
                    "  os.kill(pid,signal.SIGTERM)\n"
                )
                call(args.gpu_pod, "python", "-c", kill_code, pidfile)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=10)
                if args.diagnostic_traces:
                    copy_graph = (
                        "import pathlib,shutil,sys\n"
                        "files=list(pathlib.Path(sys.argv[1]).rglob('computation_graph.py'))\n"
                        "if len(files)==1: shutil.copyfile(files[0],sys.argv[2])\n"
                        "else: print('graph candidates:',len(files))\n"
                    )
                    call(
                        args.gpu_pod,
                        "python",
                        "-c",
                        copy_graph,
                        env["VLLM_CACHE_ROOT"],
                        remote_dir + "/computation_graph.py",
                    )
                time.sleep(2)
    print(f"campaign complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
