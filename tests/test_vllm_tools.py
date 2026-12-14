import argparse
import asyncio
import datetime
import hashlib
import http.server
import json
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_trace_fusion_maps_kernel_without_claiming_matmul_fusion(tmp_path):
    trace = tmp_path / "trace.log"
    output = tmp_path / "fusion.json"
    trace.write_text(
        "V1201 12:00:00.000000 1 source.py:1] "
        '{"artifact": {"name": "inductor_autotune_at_compile_time_code"}}\n'
        "\t# Topologically Sorted Source Nodes: [linear_3, gelu], Original ATen: [aten.addmm, aten.gelu]\n"
        "\t#   %mm : Tensor = PlaceHolder[target=mm_default_1]\n"
        "\ttriton_poi_fused_addmm_gelu_5 = async_compile.triton('triton_poi_fused_addmm_gelu_5', '''\n"
        'V1201 12:00:01.000000 1 source.py:1] {"other": true}\n'
        "\t# Topologically Sorted Source Nodes: [ignored], Original ATen: [aten.add]\n"
        "\tignored = async_compile.triton('ignored', '''\n"
    )
    command = [
        sys.executable,
        str(SCRIPTS / "summarize_vllm_trace_fusion.py"),
        "--trace",
        str(trace),
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    result = json.loads(output.read_text())
    assert result["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    assert len(result["kernels"]) == 1
    assert result["kernels"][0]["source_nodes"] == ["linear_3", "gelu"]
    assert result["kernels"][0]["fragment_placeholders"] == ["mm_default_1"]
    assert "not runtime execution" in result["note"]
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_injected_block_positions_are_reproducible():
    pytest.importorskip("aiohttp")
    position = runpy.run_path(str(SCRIPTS / "bench_vllm_stream.py"))["injected_block_position"]
    assert position(1, 5, 32, 0, 0.5) is None
    assert position(1, 5, 32, 1, 0) == 0
    assert position(1, 5, 32, 1, 1) == 31
    first = [position(1, index, 32, 0.5, 0.5) for index in range(100)]
    assert first == [position(1, index, 32, 0.5, 0.5) for index in range(100)]
    assert 20 < sum(value is not None for value in first) < 80


def test_recount_detects_changed_summary(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    terminal = {"sampled_tokens": 2, "approved_tokens": 1, "released_tokens": 1}
    record = {
        "index": 0,
        "scheduled_s": 0.1,
        "send_s": 0.1,
        "send_lag_ms": 0,
        "prompt_tokens": 3,
        "max_tokens": 1,
        "outcome": "length",
        "first_text_ms": 10.0,
        "last_text_ms": 10.0,
        "completion_ms": 20.0,
        "chunk_gaps_ms": [],
        "chunk_bytes": [1],
        "terminal": terminal,
    }

    def metric(value):
        return {"n": 1, "p50": value, "p95": value, "p99": value}

    summary = {
        "scheduled_requests": 1,
        "recorded_requests": 1,
        "outcomes": {"length": 1},
        "slo_allowed_completions": 1,
        "first_text_ms": metric(10.0),
        "completion_ms": metric(20.0),
        "visible_chunk_gap_ms": {"n": 0, "p50": None, "p95": None, "p99": None},
    }
    (run / "requests.jsonl").write_text(json.dumps(record) + "\n")
    (run / "summary.json").write_text(json.dumps(summary))
    command = [sys.executable, str(SCRIPTS / "recount_vllm_run.py"), str(run)]
    subprocess.run(
        command + ["--output", str(tmp_path / "ok.json")], check=True, capture_output=True
    )
    summary["first_text_ms"]["p95"] = 99
    (run / "summary.json").write_text(json.dumps(summary))
    bad = subprocess.run(command + ["--output", str(tmp_path / "bad.json")], capture_output=True)
    assert bad.returncode != 0
    assert json.loads((tmp_path / "bad.json").read_text())["errors"]


def test_score_comparison_enforces_bound(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    row = {"status": "ok", "prompt_ids": [1], "token_ids": [2, 3], "packets": [[2, 1, 0.4]]}
    left.write_text(json.dumps(row) + "\n")
    row["packets"][0][2] = 0.7
    right.write_text(json.dumps(row) + "\n")
    output = tmp_path / "comparison.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "compare_vllm_scores.py"),
            "--baseline",
            str(left),
            "--candidate",
            str(right),
            "--output",
            str(output),
            "--max-flips",
            "0",
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert json.loads(output.read_text())["decision_flips"] == 1


def test_compiler_log_distinguishes_serving_from_startup(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        'Graph break during startup\n{"event": "guardrail_engine_ready", "unix_time_s": 1}\n'
        "Recompiling function during serving\n"
        "Triton kernel JIT compilation during inference: example\n"
        "**CUDAGraph Stats:**\n\n| 4 | 8 | 4 | FULL | 12 |\n| 9 | 16 | 7 | PIECEWISE | 4 |\n"
    )
    output = tmp_path / "compiler.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_vllm_compiler.py"),
            "--log",
            str(log),
            "--output",
            str(output),
            "--compiler-logging-enabled",
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads(output.read_text())
    assert result["ready_markers"] == 1
    assert not result["graph_break_log_lines_after_ready"]
    assert len(result["recompile_log_lines_after_ready"]) == 1
    assert len(result["runtime_kernel_jit_log_lines_after_ready"]) == 1
    assert result["logged_cudagraph_dispatch_counts"] == {"FULL": 12, "PIECEWISE": 4}


def test_compiler_log_selects_timestamped_arrival_window(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "INFO 12-01 12:00:04 before warmup graph break\n"
        "INFO 12-01 12:00:12 log **CUDAGraph Config Settings:**\n\n"
        "**CUDAGraph Stats:**\n\n| 4 | 8 | 4 | FULL | 12 |\n"
        "INFO 12-01 12:00:13 graph break during measurement\n"
        "V1201 12:00:14.500000 recompiling function foo\n"
        "INFO 12-01 12:00:25 Triton kernel JIT compilation during inference: example\n"
        "graph break with no timestamp\n"
    )
    start = datetime.datetime(2026, 12, 1, 12, 0, 8, tzinfo=datetime.UTC).timestamp()
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"measurement_start_unix_s": start, "measurement_seconds": 10}))
    output = tmp_path / "compiler.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_vllm_compiler.py"),
            "--log",
            str(log),
            "--summary",
            str(summary),
            "--boundary-tolerance-seconds",
            "0",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    window = json.loads(output.read_text())["arrival_window"]
    assert len(window["matched_log_lines"]["graph_break"]) == 1
    assert len(window["matched_log_lines"]["recompile"]) == 1
    assert not window["matched_log_lines"]["runtime_kernel_jit"]
    assert len(window["untimed_log_lines"]["graph_break"]) == 1
    assert window["dispatch_in_tables_logged_during_window"] == {"FULL": 12}


def test_profile_summary_counts_graph_launch_and_copy_events(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"cat": "cuda_runtime", "name": "cudaGraphLaunch", "dur": 3},
                    {"cat": "cuda_driver", "name": "cuStreamSynchronize", "dur": 2},
                    {"cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Host)", "dur": 1},
                    {"cat": "gpu_memcpy", "name": "Memcpy HtoD (Host -> Device)", "dur": 1},
                    {"cat": "kernel", "name": "some_kernel", "dur": 4},
                ]
            }
        )
    )
    output = tmp_path / "profile.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_vllm_profile.py"),
            "--trace",
            str(trace),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads(output.read_text())
    assert result["tracked_runtime_event_counts"] == {"graph_launch": 1, "stream_synchronize": 1}
    assert result["gpu_copy_event_counts"] == {"device_to_host": 1, "host_to_device": 1}
    assert result["categories"]["kernel"] == 1


def test_block_bootstrap_pairs_arrivals_and_sessions(tmp_path):
    left_paths, right_paths = [], []
    for session in range(3):
        for side, offset, paths in (("left", 0, left_paths), ("right", 5, right_paths)):
            directory = tmp_path / f"{session}-{side}"
            directory.mkdir()
            rows = [
                {
                    "index": i,
                    "workload_id": i,
                    "scheduled_s": i * 10 + 1,
                    "prompt_tokens": 4,
                    "max_tokens": 8,
                    "outcome": "length",
                    "send_lag_ms": 2,
                    "first_text_ms": 10 + i + offset,
                    "completion_ms": 30 + i + offset,
                }
                for i in range(18)
            ]
            summary = {
                "workload_sha256": "work",
                "driver_sha256": "driver",
                "seed": session,
                "configured_rate": 1,
                "measurement_seconds": 180,
                "force_token_id": None,
                "all_allow": True,
                "natural_eos": False,
                "buffer_tokens": 1,
                "threshold": 0.5,
                "client_host": "host",
                "client_python": "python",
                "server": {
                    **{
                        key: "v"
                        for key in (
                            "model_id",
                            "model_revision",
                            "torch",
                            "torch_git",
                            "cuda",
                            "vllm",
                            "host",
                        )
                    },
                    "config": {},
                    "source_sha256": {},
                },
                "scheduled_requests": len(rows),
                "recorded_requests": len(rows),
                "outcomes": {"length": len(rows)},
            }
            (directory / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            path = directory / "summary.json"
            path.write_text(json.dumps(summary))
            paths.append(path)
    command = [
        sys.executable,
        str(SCRIPTS / "bootstrap_vllm_latency.py"),
        "--baseline",
        *(str(p) for p in left_paths),
        "--candidate",
        *(str(p) for p in right_paths),
        "--repetitions",
        "100",
    ]
    output = tmp_path / "ok.json"
    subprocess.run(command + ["--output", str(output)], check=True, capture_output=True)
    result = json.loads(output.read_text())
    for entry in result["comparisons"].values():
        assert entry["median_paired_session_difference"] == pytest.approx(5)
        assert entry["conditional_session_and_block_bootstrap_95"] == pytest.approx([5, 5])
    summary_path = right_paths[-1]
    original = summary_path.read_text()
    changed = json.loads(original)
    changed["server"]["packed_copy"] = True
    summary_path.write_text(json.dumps(changed))
    result = subprocess.run(
        command + ["--output", str(tmp_path / "mixed.json")], capture_output=True
    )
    assert result.returncode != 0
    assert b"session condition differs" in result.stderr
    summary_path.write_text(original)
    changed = json.loads(original)
    changed["server"]["source_sha256"]["qwen3"] = "different"
    summary_path.write_text(json.dumps(changed))
    result = subprocess.run(
        command + ["--output", str(tmp_path / "source.json")], capture_output=True
    )
    assert result.returncode != 0
    assert b"session server sources differ" in result.stderr
    summary_path.write_text(original)
    path = right_paths[0].parent / "requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["scheduled_s"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = subprocess.run(command + ["--output", str(tmp_path / "bad.json")], capture_output=True)
    assert result.returncode != 0
    assert b"manifest differs" in result.stderr


def test_fast_block_bootstrap_matches_reference(monkeypatch):
    import random
    import statistics

    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = runpy.run_path(str(SCRIPTS / "bootstrap_vllm_latency.py"))
    rng = random.Random(100)
    pairs = []
    for _ in range(3):
        groups = [[] for _ in range(5)]
        for group in groups[:-1]:
            for i in range(12):
                pair = []
                for _ in range(2):
                    pair.append(
                        {
                            "outcome": "length" if i % 5 else "client_error",
                            "first_text_ms": None if i % 7 == 0 else rng.uniform(1, 500),
                            "completion_ms": rng.uniform(50, 1000),
                            "send_lag_ms": rng.uniform(0, 5),
                        }
                    )
                group.append(tuple(pair))
        reference = module["measure"](groups)
        fast = module["measure_prepared"](module["prepare_groups"](groups))
        assert fast == pytest.approx(reference, abs=1e-10)
        assert module["measure_prepared"](module["prepare_groups"]([[]])) is None
        pairs.append((None, None, groups))
    result, rejected = module["bootstrap"](pairs, 100, 123)
    draw = random.Random(123)
    samples = {name: [] for name in module["METRICS"]}
    reference_rejected = 0
    while len(samples[module["METRICS"][0]]) < 100:
        values = []
        for _ in pairs:
            groups = draw.choice(pairs)[2]
            measured = module["measure"](draw.choices(groups, k=len(groups)))
            if measured is None:
                break
            values.append(measured)
        if len(values) != len(pairs):
            reference_rejected += 1
            continue
        for name in samples:
            samples[name].append(statistics.median(value[name] for value in values))
    assert rejected == reference_rejected
    for name in samples:
        expected = [module["quantile"](samples[name], fraction) for fraction in (0.025, 0.975)]
        assert result[name]["conditional_session_and_block_bootstrap_95"] == pytest.approx(
            expected, abs=1e-10
        )


def test_campaign_exec_timeouts_cover_work_and_bound_stalls():
    timeout = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))["command_timeout"]
    args = argparse.Namespace(audit_requests=64, audit_concurrency=32, audit_timeout=300)
    assert timeout(["audit_vllm_stream.py"], args) == 720
    assert timeout(["bench_vllm_stream.py", "--duration", "600"], args) == 1500
    assert timeout(["python", "-c", "pass"], args) == 900


def test_campaign_audit_always_receives_the_workload():
    options = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))[
        "audit_workload_options"
    ]
    assert options("/data/workload.jsonl", None) == ["--workload", "/data/workload.jsonl"]
    assert options("/data/workload.jsonl", [64, 2056]) == [
        "--workload",
        "/data/workload.jsonl",
        "--prompt-lengths",
        "64",
        "2056",
    ]


def test_campaign_condition_order_balances_positions():
    order = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))["condition_order"]
    for conditions in (["stock", "patch", "strict"], [str(i) for i in range(7)]):
        orders = [order(conditions, 123, session) for session in range(5)]
        assert orders == [order(conditions, 123, session) for session in range(5)]
        for position in range(len(conditions)):
            counts = [sum(row[position] == condition for row in orders) for condition in conditions]
            assert max(counts) - min(counts) <= 1


def test_idle_check_requires_three_consecutive_empty_samples():
    code = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))["IDLE_CHECK_CODE"]

    class Handler(http.server.BaseHTTPRequestHandler):
        values = iter([2, 0, 0, 0])

        def do_GET(self):
            body = json.dumps({"unfinished_requests": next(self.values)}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, f"http://127.0.0.1:{server.server_port}/health", "10"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    event = json.loads(result.stdout)
    assert event["event"] == "idle_before_rate"
    assert event["samples"] == 4


def test_remote_exec_recovers_finished_command_from_marker(tmp_path):
    fake = tmp_path / "oc"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess,sys,time\n"
        "command=sys.argv[sys.argv.index('--')+1:]\n"
        "result=subprocess.run(command)\n"
        "if command[0]=='bash': time.sleep(30)\n"
        "sys.exit(result.returncode)\n"
    )
    fake.chmod(0o755)
    execute = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))[
        "remote_exec_with_marker"
    ]
    options = {"probe_after": 0.1, "poll_interval": 0.05, "marker_dir": str(tmp_path)}
    assert execute([str(fake)], "pod", [sys.executable, "-c", "pass"], 4, **options).returncode == 0
    with pytest.raises(subprocess.CalledProcessError) as error:
        execute([str(fake)], "pod", [sys.executable, "-c", "raise SystemExit(7)"], 4, **options)
    assert error.value.returncode == 7
    child_pid = tmp_path / "child.pid"
    sleeper = (
        "import os,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "time.sleep(30)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        execute(
            [str(fake)],
            "pod",
            [sys.executable, "-c", sleeper, str(child_pid)],
            0.7,
            probe_after=10,
            poll_interval=0.05,
            marker_dir=str(tmp_path),
        )
    pid = int(child_pid.read_text())
    stat = Path(f"/proc/{pid}/stat")
    for _ in range(40):
        if not stat.exists() or stat.read_text().split()[2] == "Z":
            break
        time.sleep(0.05)
    assert not stat.exists() or stat.read_text().split()[2] == "Z"


@pytest.mark.parametrize("remote_exit", [0, 7])
def test_remote_exec_waits_for_marker_after_early_local_success(tmp_path, remote_exit):
    fake = tmp_path / "oc"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess,sys\n"
        "command=sys.argv[sys.argv.index('--')+1:]\n"
        "if command[0]=='bash':\n"
        " subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,"
        "stderr=subprocess.DEVNULL,start_new_session=True)\n"
        " sys.exit(0)\n"
        "sys.exit(subprocess.run(command).returncode)\n"
    )
    fake.chmod(0o755)
    execute = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))[
        "remote_exec_with_marker"
    ]
    command = [
        sys.executable,
        "-c",
        f"import time; time.sleep(.4); raise SystemExit({remote_exit})",
    ]
    started = time.monotonic()
    options = {"probe_after": 10, "poll_interval": 0.05, "marker_dir": str(tmp_path)}
    if remote_exit:
        with pytest.raises(subprocess.CalledProcessError) as error:
            execute([str(fake)], "pod", command, 4, **options)
        assert error.value.returncode == remote_exit
    else:
        assert execute([str(fake)], "pod", command, 4, **options).returncode == 0
    assert time.monotonic() - started >= 0.3


def test_remote_exec_times_out_when_success_has_no_marker(tmp_path):
    fake = tmp_path / "oc"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess,sys\n"
        "command=sys.argv[sys.argv.index('--')+1:]\n"
        "if command[0]=='bash': sys.exit(0)\n"
        "sys.exit(subprocess.run(command).returncode)\n"
    )
    fake.chmod(0o755)
    execute = runpy.run_path(str(SCRIPTS / "run_vllm_openshift_campaign.py"))[
        "remote_exec_with_marker"
    ]
    with pytest.raises(subprocess.TimeoutExpired):
        execute(
            [str(fake)],
            "pod",
            [sys.executable, "-c", "pass"],
            0.4,
            probe_after=10,
            poll_interval=0.05,
            marker_dir=str(tmp_path),
        )


def test_slo_sensitivity_counts_errors_and_scheduling_lag(tmp_path):
    rows = [
        {
            "index": 0,
            "outcome": "length",
            "first_text_ms": 100,
            "completion_ms": 500,
            "send_lag_ms": 0,
            "prompt_tokens": 100,
            "terminal": {"released_tokens": 10},
        },
        {
            "index": 1,
            "outcome": "length",
            "first_text_ms": 499,
            "completion_ms": 700,
            "send_lag_ms": 5,
            "prompt_tokens": 100,
            "terminal": {"released_tokens": 10},
        },
        {"index": 2, "outcome": "client_error", "first_text_ms": None},
        {"index": 3, "outcome": "block", "first_text_ms": 10},
    ]
    summary = {
        "scheduled_requests": 4,
        "recorded_requests": 4,
        "wall_seconds_including_drain": 10,
        "outcomes": {"length": 2, "client_error": 1, "block": 1},
    }
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    output = tmp_path / "slo.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "analyze_vllm_slo_sensitivity.py"),
            "--summary",
            str(tmp_path / "summary.json"),
            "--output",
            str(output),
            "--short-first-ms",
            "500",
            "--per-released-token-ms",
            "50",
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads(output.read_text())["budgets"][0]
    assert result["met_counts"] == {"send_to_response": 2, "scheduled_to_response": 1}
    assert result["offered_fractions"] == {"send_to_response": 0.5, "scheduled_to_response": 0.25}


def test_campaign_analysis_rejects_incomplete_matrix(tmp_path):
    rate = tmp_path / "campaign" / "session-0-stock" / "rate-1"
    rate.mkdir(parents=True)
    (rate / "summary.json").write_text("{}")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "analyze_vllm_campaign.py"),
            str(tmp_path / "campaign"),
            "--candidate",
            "strict",
            "--expected-sessions",
            "1",
            "--expected-rates",
            "1",
            "--output",
            str(tmp_path / "analysis"),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert b"campaign matrix differs" in result.stderr


def test_warmup_gate_checks_hash_outcomes_and_coverage(tmp_path):
    workload = tmp_path / "workload.jsonl"
    content = "".join(
        json.dumps(row) + "\n"
        for row in [
            {"prompt_token_ids": [1, 2], "max_tokens": 128},
            {"prompt_token_ids": [1] * 513, "max_tokens": 256},
        ]
    )
    workload.write_text(content)
    warmup = tmp_path / "warmup"
    warmup.mkdir()
    rows = [
        {
            "index": 0,
            "prompt_tokens": 2,
            "max_tokens": 128,
            "outcome": "length",
            "first_text_ms": 1,
        },
        {
            "index": 1,
            "prompt_tokens": 513,
            "max_tokens": 256,
            "outcome": "length",
            "first_text_ms": 2,
        },
    ]
    summary = {
        "workload_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "measurement_seconds": 120,
        "scheduled_requests": 2,
        "recorded_requests": 2,
        "outcomes": {"length": 2},
    }
    (warmup / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (warmup / "summary.json").write_text(json.dumps(summary))
    command = [
        sys.executable,
        str(SCRIPTS / "check_vllm_warmup.py"),
        "--workload",
        str(workload),
        "--warmup",
        str(warmup),
    ]
    subprocess.run(
        command + ["--output", str(tmp_path / "good.json")], check=True, capture_output=True
    )
    rows[1].update(outcome="client_error", first_text_ms=None)
    summary["outcomes"] = {"length": 1, "client_error": 1}
    (warmup / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (warmup / "summary.json").write_text(json.dumps(summary))
    result = subprocess.run(command + ["--output", str(tmp_path / "bad.json")], capture_output=True)
    assert result.returncode != 0
    assert json.loads((tmp_path / "bad.json").read_text())["status"] == "failed"


def test_optimization_selection_checks_registered_runs(tmp_path):
    campaign = tmp_path / "campaign"
    for session in range(3):
        for condition in ("strict", "packed"):
            for rate in (1, 8, 12):
                directory = campaign / f"session-{session}-{condition}" / f"rate-{rate}"
                directory.mkdir(parents=True)
                delta = (-10 if rate == 8 else -1) if condition == "packed" else 0
                server = {
                    key: "v"
                    for key in (
                        "model_id",
                        "model_revision",
                        "torch",
                        "torch_git",
                        "cuda",
                        "vllm",
                        "host",
                    )
                }
                server.update(
                    config={"engine_stats": True},
                    source_sha256={"server": "sha"},
                    mode="strict",
                    packed_copy=condition == "packed",
                    stats_interval_seconds=10,
                    unfinished_requests=0,
                )
                summary = {
                    "workload_sha256": "work",
                    "driver_sha256": "driver",
                    "seed": session,
                    "configured_rate": rate,
                    "measurement_seconds": 60,
                    "force_token_id": None,
                    "all_allow": True,
                    "natural_eos": False,
                    "buffer_tokens": 1,
                    "threshold": 0.5,
                    "client_host": "host",
                    "client_python": "python",
                    "client_keepalive_seconds": 4,
                    "server": server,
                    "first_text_ms": {"p50": 100 + delta, "p95": 120 + delta},
                    "completion_ms": {"p50": 200 + delta, "p95": 220 + delta},
                    "slo_goodput_per_second_including_drain": 1,
                    "outcomes": {"length": 1},
                }
                row = {
                    "index": 0,
                    "workload_id": 0,
                    "outcome": "length",
                    "first_text_ms": 100 + delta,
                }
                (directory / "summary.json").write_text(json.dumps(summary))
                (directory / "requests.jsonl").write_text(json.dumps(row) + "\n")
    config = {
        "development_workload_sha256": "work",
        "arrival_window_seconds": 60,
        "server_sha256": "sha",
        "engine_stats": True,
        "stats_interval_seconds": 10,
        "client_keepalive_seconds": 4,
        "require_idle_at_start": True,
        "all_allow": True,
        "natural_eos": False,
        "buffer_tokens": 1,
        "force_token_id": None,
        "development_sessions": 3,
        "primary_rate_per_second": 8,
        "promotion_rule": {
            "median_paired_first_text_p95_difference_ms_at_8_max": -5,
            "sessions_with_negative_p95_difference_at_8_min": 2,
            "median_paired_first_text_p50_difference_ms_at_8_max": 2,
            "median_paired_first_text_p95_difference_ms_at_1_max": 2,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    gates = tmp_path / "gates.json"
    gates.write_text('["packed"]')
    command = [
        sys.executable,
        str(SCRIPTS / "select_vllm_optimization.py"),
        "--campaign",
        str(campaign),
        "--config",
        str(config_path),
        "--feature-gates",
        str(gates),
        "--candidate",
        "packed",
    ]
    output = tmp_path / "selected.json"
    subprocess.run(command + ["--output", str(output)], check=True, capture_output=True)
    assert json.loads(output.read_text())["selected"] == "packed"
    gates.write_text("[]")
    result = subprocess.run(command + ["--output", str(tmp_path / "bad.json")], capture_output=True)
    assert result.returncode != 0


def test_backpressure_audit_requires_pause_and_checks_tokens(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: argparse.Namespace(decode=lambda *a, **k: "aa"),
    )
    end = {
        "type": "end",
        "status": "length",
        "token_ids": [20, 20, 20],
        "score_packets": [[11, 0, 0.1], [20, 1, 0.2], [20, 2, 0.3]],
        "released_token_ids": [20, 20],
        "approved_token_ids": [20, 20],
        "discarded_unscored": 0,
    }
    data = (json.dumps({"type": "text", "text": "aa"}) + "\n" + json.dumps(end) + "\n").encode()
    (tmp_path / "response.jsonl").write_bytes(data)
    (tmp_path / "client.json").write_text(
        json.dumps(
            {
                "status": 200,
                "client_address": ["client", 123],
                "prompt_ids": [11],
                "max_tokens": 2,
                "hold_started_unix_s": 10,
                "reading_resumed_unix_s": 20,
                "response_sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    )
    server_log = tmp_path / "server.log"
    server_log.write_text(
        json.dumps(
            {
                "event": "test_transport_paused",
                "peer": ["client", 123],
                "unix_time_s": 15,
                "write_buffer_bytes": 4097,
            }
        )
        + "\n"
    )
    verify = runpy.run_path(str(SCRIPTS / "audit_vllm_backpressure.py"))["verify"]
    args = argparse.Namespace(output=tmp_path, server_log=server_log, model="model")
    verify(args)
    assert json.loads((tmp_path / "verification.json").read_text())["delivered_tokens"] == 2
    (tmp_path / "verification.json").unlink()
    server_log.write_text("")
    with pytest.raises(ValueError, match="no matching server transport pause"):
        verify(args)


def test_backpressure_client_reads_http_after_hold(tmp_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"type":"text","text":"ok"}\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    workload = tmp_path / "workload.jsonl"
    workload.write_text(json.dumps({"prompt_token_ids": [1, 2]}) + "\n")
    output = tmp_path / "received"
    try:
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "audit_vllm_backpressure.py"),
                "receive",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.server_port),
                "--workload",
                str(workload),
                "--output",
                str(output),
                "--prompt-tokens",
                "2",
                "--max-tokens",
                "2",
                "--hold-seconds",
                "3",
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    metadata = json.loads((output / "client.json").read_text())
    assert metadata["reading_resumed_unix_s"] - metadata["hold_started_unix_s"] >= 3
    assert json.loads((output / "response.jsonl").read_text())["text"] == "ok"


def test_backlog_trace_uses_send_and_completion_times():
    backlog = runpy.run_path(str(SCRIPTS / "estimate_vllm_capacity.py"))["backlog_trace"]
    rows = [
        {"scheduled_s": 0, "send_s": 0, "completion_ms": 2000},
        {"scheduled_s": 1, "send_s": 1, "completion_ms": 1000},
        {"scheduled_s": 2, "send_s": 2, "completion_ms": 2000},
    ]
    trace, slope = backlog(rows, duration=4, interval=1)
    assert [row["in_flight"] for row in trace] == [1, 2, 1, 1, 0]
    assert slope == -0.5
    trace, _ = backlog(
        [{"scheduled_s": 0, "send_s": 2, "completion_ms": 1000}], duration=4, interval=1
    )
    assert [row["pending_total"] for row in trace] == [1, 1, 1, 0, 0]
    assert trace[0]["scheduled_not_sent"] == 1


def test_resource_summary_uses_cgroup_deltas(tmp_path):
    samples = tmp_path / "resources.jsonl"
    output = tmp_path / "summary.json"
    rows = [
        {
            "unix_time_s": 10,
            "monotonic_s": 10,
            "gpu": ["GPU-1", "20", "1000", "200", "1200", "50"],
            "nvidia_smi_status": 0,
            "cgroup_cpu_stat": "usage_usec 100\nnr_periods 2\nnr_throttled 1",
            "cgroup_memory_current": "10000",
        },
        {
            "unix_time_s": 12,
            "monotonic_s": 12,
            "gpu": ["GPU-1", "40", "1200", "250", "1300", "52"],
            "nvidia_smi_status": 0,
            "cgroup_cpu_stat": "usage_usec 2000100\nnr_periods 4\nnr_throttled 2",
            "cgroup_memory_current": "12000",
        },
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows))
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_vllm_resources.py"),
            str(samples),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads(output.read_text())
    assert report["mean_cgroup_cpu_cores"] == 1
    assert report["throttled_period_fraction"] == 0.5
    assert report["gpu_memory_mib"]["max"] == 1200


def test_resource_summary_reports_window_trend(tmp_path):
    samples = tmp_path / "resources.jsonl"
    rows = [
        {
            "unix_time_s": t,
            "monotonic_s": t,
            "gpu": ["GPU-1", "20", str(memory), "200", "1200", "50"],
            "nvidia_smi_status": 0,
        }
        for t, memory in ((0, 100), (1800, 120), (3600, 140))
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "summary.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_vllm_resources.py"),
            str(samples),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    trend = json.loads(output.read_text())["trends"]["gpu_memory_mib"]
    assert trend["change"] == pytest.approx(40)
    assert trend["linear_slope_per_hour"] == pytest.approx(40)


def test_stream_driver_accounts_for_stop_and_injected_blocks(tmp_path):
    web = pytest.importorskip("aiohttp.web")
    run = runpy.run_path(str(SCRIPTS / "bench_vllm_stream.py"))["run"]
    workload = tmp_path / "workload.jsonl"
    workload.write_text(json.dumps({"id": 1, "prompt_token_ids": [1, 2], "max_tokens": 1}) + "\n")

    async def scenario():
        app = web.Application()

        async def health(_request):
            return web.json_response({"mode": "fixture"})

        async def generate(request):
            body = await request.json()
            blocked = "inject" in body
            terminal = {
                "type": "end",
                "status": "block" if blocked else "stop_string",
                "sampled_tokens": 2,
                "approved_tokens": 0 if blocked else 1,
                "released_tokens": 0 if blocked else 1,
                "observed_preemptions": 2,
                "cached_prompt_tokens": 5,
            }
            events = ([] if blocked else [{"type": "text", "text": "A"}]) + [terminal]
            return web.Response(
                body="".join(json.dumps(event) + "\n" for event in events),
                content_type="application/x-ndjson",
            )

        app.router.add_get("/health", health)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            for rate in (0, 1):
                output = tmp_path / f"run-{rate}"
                args = argparse.Namespace(
                    output=output,
                    workload=workload,
                    url=f"http://127.0.0.1:{port}",
                    rate=10,
                    duration=0.5,
                    timeout=10,
                    drain_timeout=10,
                    resource_interval=0.05,
                    client_keepalive_seconds=15,
                    client_fd_limit=64,
                    seed=123,
                    all_allow=True,
                    natural_eos=False,
                    buffer_tokens=1,
                    threshold=0.75,
                    force_token_id=None,
                    inject_block_rate=rate,
                    inject_block_fraction=0.5,
                    fail_on_error=True,
                )
                await run(args)
                summary = json.loads((output / "summary.json").read_text())
                assert summary["scheduled_requests"] > 0
                assert summary["observed_preempted_requests"] == summary["scheduled_requests"]
                assert summary["observed_cache_hit_requests"] == summary["scheduled_requests"]
                assert (output / "client-resources.jsonl").read_text()
                if rate:
                    assert summary["outcomes"] == {"block": summary["scheduled_requests"]}
                    assert summary["planned_injected_blocks"] == summary["scheduled_requests"]
                else:
                    assert summary["outcomes"] == {"stop_string": summary["scheduled_requests"]}
                    assert summary["slo_allowed_completions"] == summary["scheduled_requests"]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
