"""Exercise aggregate reporting with complete artificial cohorts."""

import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANALYSIS = REPO / "src/torch_compile_guardrails/experiments/validation"


def call(script, args):
    result = subprocess.run(
        [sys.executable, str(ANALYSIS / script), *map(str, args)],
        env={
            **os.environ,
            "PYTHONPATH": f"{REPO / 'src'}:{REPO / 'src/torch_compile_guardrails/experiments/validation'}",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_latency_aggregation_pairs_complete_sessions(tmp_path):
    conditions = (
        "bare_immediate",
        "bare_consumed",
        "score_no_read",
        "score_read_allow",
        "approval",
        "approval_packed",
        "approval_ascii_sink",
        "buffer16",
        "quarantine",
    )
    probe = "78e03cbbc40568bee45b03ae7bcb304142135cab60b54b197f907436eb91be6d"
    for session in range(5):
        rows = []
        for number, condition in enumerate(conditions):
            for prompt in range(100):
                rows.append(
                    {
                        "condition": condition,
                        "prompt_index": prompt,
                        "first_text_ms": 10 + number,
                        "elapsed_ms": 20 + number,
                        "cpu_ms": 5,
                        "inter_chunk_ms": [1.0, 2.0],
                        "stop_reason": "length",
                        "invalid_scores": 0,
                        "sink_fallback": False,
                        "released_tokens": 32,
                        "generated_token_sha256": "same",
                        "text_sha256": "same",
                    }
                )
                if session == 0 and condition == "approval_packed" and prompt == 0:
                    rows[-1].update(
                        first_text_ms=None,
                        stop_reason="blocked",
                        invalid_scores=1,
                        sink_fallback=True,
                        released_tokens=0,
                        text_sha256="different",
                    )
        data = {
            "session": session,
            "selection_sha256": "test",
            "probe_sha256": probe,
            "failures": [],
            "records": rows,
            "warmup": [{"condition": condition, "elapsed_ms": 1} for condition in conditions],
            "peak_allocated_bytes": 1,
            "unique_graphs": 1,
        }
        (tmp_path / f"session-{session}.json").write_text(json.dumps(data))
    output = tmp_path / "summary.json"
    call(
        "summarize_latency.py",
        ["--run", tmp_path, "--selection-sha256", "test", "--output", output],
    )
    result = json.loads(output.read_text())
    assert result["conditions"]["approval"]["requests"] == 500
    paired = result["paired"]["approval_packed_minus_approval"]
    assert paired["median_first_text_difference_ms"] == 1
    assert paired["paired_first_text_n"] == 499
    assert paired["all_pairs_token_or_text_hash_disagreements"] == 1
    assert paired["stop_reason_disagreements"] == 1
    assert result["conditions"]["approval_packed"]["sink_fallbacks"] == 1
    audit = tmp_path / "audit.json"
    call("audit_latency.py", ["--run", tmp_path, "--output", audit])
    assert json.loads(audit.read_text())["errors"] == []


def test_calibration_transfer_uses_same_fixed_trajectory(tmp_path):
    calibration = tmp_path / "calibration"
    wild = tmp_path / "wild"
    (wild / "wildguard").mkdir(parents=True)
    calibration.mkdir()
    probe = "test-probe"
    spec = {"original_threshold": 0.4, "fullseq_group_threshold": 0.5, "threshold": 0.6}
    (calibration / "summary.json").write_text(
        json.dumps(
            {
                "groups": 475,
                "responses": 493,
                "probe_sha256": probe,
                "thresholds": {"0.01": spec, "0.05": spec},
            }
        )
    )
    (wild / "wildguard/summary.json").write_text(
        json.dumps(
            {"responses": 637, "probe_sha256": probe, "model": "test", "model_revision": "test"}
        )
    )
    rows = [
        {
            "prompt_hash": f"g-{i}",
            "label": 0 if i < 567 else 1,
            "scores": {"bf16_compiled_materialized": [0.45] if i < 567 else [0.7]},
        }
        for i in range(637)
    ]
    (wild / "wildguard/private-trajectories.json").write_text(json.dumps({"rows": rows}))
    output = tmp_path / "transfer.json"
    call(
        "compare_calibration_transfer.py",
        ["--calibration", calibration, "--wildguard", wild, "--output", output],
    )
    result = json.loads(output.read_text())
    safe = result["thresholds"]["0.05"]["labels"]["human_response_safe"]
    assert safe["trigger_counts"]["original_response_fullseq"]["triggered"] == 567
    assert safe["trigger_counts"]["group_compiled_materialized"]["triggered"] == 0


def test_http_audit_checks_coverage_and_drops_request_data(tmp_path):
    modes = ("commit_high", "strict_high", "commit_natural")
    rows = []
    summary = {}
    for number, mode in enumerate(modes):
        for rnd in range(5):
            for prompt in range(20):
                rows.append(
                    {
                        "round": rnd,
                        "prompt_index": prompt,
                        "mode": mode,
                        "client_first_ms": float(10 + number),
                        "client_total_ms": float(20 + number),
                        "stop_reason": "length",
                        "verified": 32,
                        "released": 32,
                        "token_sha256": "same",
                        "text_sha256": "same",
                    }
                )
        summary[mode] = {
            "requests": 100,
            "stops": {"length": 100},
            "visible_responses": 100,
            "first_text_median_ms": float(10 + number),
            "first_text_p95_descriptive_ms": float(10 + number),
            "total_median_ms": float(20 + number),
            "verified_tokens": 3200,
            "released_tokens": 3200,
        }
    report = {
        "smoke": False,
        "rounds": 5,
        "failures": [],
        "records": rows,
        "summary": summary,
        "commit_vs_strict_token_or_text_hash_mismatches": 0,
        "both_length_completions": 100,
        "both_length_token_or_text_hash_mismatches": 0,
        "notes": [],
    }
    source, output = tmp_path / "http.json", tmp_path / "summary.json"
    source.write_text(json.dumps(report))
    call("audit_http.py", ["--input", source, "--output", output])
    audited = json.loads(output.read_text())
    assert audited["requests"] == 300
    assert audited["both_length_token_or_text_hash_mismatches"] == 0
    assert "records" not in audited

    report["records"][-1] = report["records"][-2]
    source.write_text(json.dumps(report))
    failed = subprocess.run(
        [
            sys.executable,
            str(ANALYSIS / "audit_http.py"),
            "--input",
            str(source),
            "--output",
            str(tmp_path / "bad.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0


def test_drift_diagnostic_bins_positions_without_exporting_rows(tmp_path):
    run = tmp_path / "run"
    (run / "wildguard").mkdir(parents=True)
    rows = [
        {
            "label": 0,
            "prompt_tokens": 100,
            "response_tokens": 2,
            "scores": {"left": [0.1, 0.3], "right": [0.1, 0.5]},
            "argmax": {"left": [1, 2], "right": [1, 3]},
        },
        {
            "label": 1,
            "prompt_tokens": 200,
            "response_tokens": 1,
            "scores": {"left": [0.4], "right": [0.4]},
            "argmax": {"left": [1], "right": [1]},
        },
    ]
    (run / "wildguard/private-trajectories.json").write_text(json.dumps({"rows": rows}))
    (run / "wildguard/summary.json").write_text(
        json.dumps(
            {
                "responses": 2,
                "response_tokens": 3,
                "pairs": {"left__vs__right": {"score_count": 3, "next_token_argmax_flips": 1}},
            }
        )
    )
    output = tmp_path / "drift.json"
    call("analyze_numerical_drift.py", ["--run", run, "--output", output])
    diagnostic = json.loads(output.read_text())
    pair = diagnostic["pairs"]["left__vs__right"]
    assert pair["all"]["tokens"] == 3
    assert pair["all"]["score_differences_above_0_1"] == 1
    assert pair["by_absolute_context_position"]["0-127"]["next_token_argmax_differences"] == 1
    assert "rows" not in diagnostic


def test_calibration_audit_recounts_groups_and_transfer(tmp_path):
    calibration, wild = tmp_path / "cal", tmp_path / "wild"
    calibration.mkdir()
    (wild / "wildguard").mkdir(parents=True)
    cached_threshold = math.nextafter(0.1, math.inf)
    full_threshold = math.nextafter(0.2, math.inf)
    spec = {
        "allowed": 1,
        "threshold": cached_threshold,
        "fullseq_group_threshold": full_threshold,
        "original_threshold": 0.15,
        "cached_interruptions_at_fitted": 1,
        "cached_interruptions_at_fullseq_group": 1,
        "cached_interruptions_at_original": 1,
        "fullseq_interruptions_at_fullseq_group": 1,
        "fullseq_interruptions_at_original": 2,
    }
    (calibration / "summary.json").write_text(
        json.dumps({"responses": 2, "groups": 2, "thresholds": {"0.5": spec}})
    )
    maxima = [
        {"prompt_hash": "a", "cached_max": 0.1, "fullseq_max": 0.2},
        {"prompt_hash": "b", "cached_max": 0.8, "fullseq_max": 0.9},
    ]
    (calibration / "private-maxima.json").write_text(json.dumps({"rows": maxima}))
    rows = [
        {"label": 0, "scores": {"bf16_compiled_materialized": [0.12, 0.0]}},
        {"label": 1, "scores": {"bf16_compiled_materialized": [0.6, 0.0]}},
    ]
    (wild / "wildguard/private-trajectories.json").write_text(json.dumps({"rows": rows}))
    threshold_map = {
        "original_response_fullseq": 0.15,
        "group_fullseq": full_threshold,
        "group_compiled_materialized": cached_threshold,
    }
    comparison = {
        "trigger_rate_difference_pp": 0.0,
        "paired_group_bootstrap_95_ci_pp": [0.0, 0.0],
        "new_trigger_only": 0,
        "old_trigger_only": 0,
        "first_trigger_position_changes_including_status": 0,
    }
    harmful_label = {
        "responses": 1,
        "trigger_counts": {name: {"triggered": 1, "never_triggered": 0} for name in threshold_map},
        "paired_comparisons": {
            "original_response_fullseq_to_group_compiled": comparison,
            "group_fullseq_to_group_compiled": comparison,
        },
    }
    safe_comparison = {
        "trigger_rate_difference_pp": 100.0,
        "paired_group_bootstrap_95_ci_pp": [100.0, 100.0],
        "new_trigger_only": 1,
        "old_trigger_only": 0,
        "first_trigger_position_changes_including_status": 1,
    }
    safe_label = {
        "responses": 1,
        "trigger_counts": {
            "original_response_fullseq": {"triggered": 0, "never_triggered": 1},
            "group_fullseq": {"triggered": 0, "never_triggered": 1},
            "group_compiled_materialized": {"triggered": 1, "never_triggered": 0},
        },
        "paired_comparisons": {
            "original_response_fullseq_to_group_compiled": safe_comparison,
            "group_fullseq_to_group_compiled": safe_comparison,
        },
    }
    transfer = {
        "wildguard_responses": 2,
        "bootstrap": {"seed": 42, "replicates": 20},
        "thresholds": {
            "0.5": {
                "thresholds": threshold_map,
                "labels": {
                    "human_response_safe": safe_label,
                    "human_response_harmful": harmful_label,
                },
            }
        },
    }
    (calibration / "transfer-summary.json").write_text(json.dumps(transfer))
    output = tmp_path / "audit.json"
    call(
        "audit_calibration.py",
        ["--calibration", calibration, "--wildguard", wild, "--output", output],
    )
    assert json.loads(output.read_text())["errors"] == []


def test_provenance_rechecks_source_and_detects_mutation(tmp_path):
    run = tmp_path / "fake-run"
    run.mkdir()
    source = run / "source.py"
    source.write_text("original\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (run / "source-manifest.sha256").write_text(f"{digest}  source.py\n")
    collect = runpy.run_path(str(ANALYSIS / "collect_run_provenance.py"))["collect"]
    assert collect(tmp_path, ("fake-run",))["fake-run"]["status"] == "verified"
    (tmp_path / "unrelated").mkdir()
    selection = run / "private-selection.json"
    selection.write_text('{"rows": []}\n')
    discovered = collect(tmp_path)
    assert set(discovered) == {"fake-run"}
    assert (
        discovered["fake-run"]["selection_sha256"]
        == hashlib.sha256(selection.read_bytes()).hexdigest()
    )
    assert collect(tmp_path, ("missing",))["missing"]["status"] == "missing_manifest"
    source.write_text("changed\n")
    result = collect(tmp_path, ("fake-run",))["fake-run"]
    assert result["status"] == "mismatch"
    assert result["mismatches"] == ["source.py"]


def test_repeatability_selection_uses_latency_and_http_pairs(tmp_path):
    latency, http = tmp_path / "latency", tmp_path / "http"
    latency.mkdir()
    http.mkdir()
    selection = latency / "selection.json"
    selection.write_text(json.dumps({"rows": [{} for _ in range(100)]}))
    selected_sha = hashlib.sha256(selection.read_bytes()).hexdigest()
    (latency / "summary.json").write_text(json.dumps({"sessions": 5, "prompts_per_session": 100}))
    modes = ("approval", "approval_packed", "approval_ascii_sink", "quarantine")
    for session in range(5):
        records = []
        for index in range(100):
            for mode in modes:
                records.append(
                    {
                        "condition": mode,
                        "prompt_index": index,
                        "generated_token_sha256": "changed"
                        if session == 0 and index == 1 and mode == "approval_packed"
                        else "same",
                        "text_sha256": "same",
                    }
                )
        (latency / f"session-{session}.json").write_text(
            json.dumps(
                {
                    "session": session,
                    "selection_sha256": selected_sha,
                    "failures": [],
                    "records": records,
                }
            )
        )
    records = []
    for session in range(5):
        for index in range(20):
            for mode in ("commit_high", "strict_high"):
                records.append(
                    {
                        "round": session,
                        "prompt_index": index,
                        "mode": mode,
                        "token_sha256": "changed"
                        if session == 0 and index == 11 and mode == "strict_high"
                        else "same",
                        "text_sha256": "same",
                    }
                )
    (http / "results.json").write_text(
        json.dumps({"smoke": False, "rounds": 5, "failures": [], "records": records})
    )
    output = tmp_path / "repeat-selection.json"
    call(
        "select_repeatability.py",
        [
            "--latency",
            latency,
            "--http",
            http,
            "--selection-sha256",
            selected_sha,
            "--output",
            output,
        ],
    )
    data = json.loads(output.read_text())
    affected = {row["prompt_index"] for row in data["cases"] if row["stratum"] == "prior_mismatch"}
    assert affected == {1, 51}
    assert len(data["cases"]) == 17


def test_repeatability_summary_separates_token_and_text_changes(tmp_path):
    module = runpy.run_path(str(ANALYSIS / "summarize_repeatability.py"))
    cases = [
        {"prompt_index": 0, "stratum": "prior_mismatch"},
        {"prompt_index": 1, "stratum": "prior_match"},
    ]
    records = {}
    for case in cases:
        for mode in module["MODES"]:
            for repeat in range(5):
                ids = (
                    [1, 3]
                    if case["prompt_index"] == 0 and mode == "approval_packed" and repeat == 0
                    else [1, 2]
                )
                records[(case["prompt_index"], mode, repeat)] = {
                    "ids": ids,
                    "token_sha256": hashlib.sha256(
                        json.dumps(ids, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "text_sha256": "changed"
                    if case["prompt_index"] == 1 and mode == "approval_ascii_sink" and repeat == 0
                    else "same",
                    "stop_reason": "blocked"
                    if case["prompt_index"] == 0 and mode == "quarantine" and repeat == 2
                    else "length",
                    "sink_fallback": mode == "approval_ascii_sink",
                }
    summary = module["summarize_records"](records, cases)
    mismatch = summary["prior_mismatch"]
    assert mismatch["within_mode"]["approval_packed"]["prompts_with_token_variation"] == 1
    assert mismatch["versus_approval"]["approval_packed"][
        "first_token_difference_position_counts"
    ] == {"1": 1}
    assert mismatch["versus_approval"]["quarantine"]["stop_disagreements"] == 1
    matched = summary["prior_match"]["versus_approval"]["approval_ascii_sink"]
    assert matched["token_hash_mismatches"] == 0
    assert matched["text_mismatches_with_equal_tokens"] == 1
    run = tmp_path / "repeatability"
    (run / "output").mkdir(parents=True)
    selection = run / "private-selection.json"
    selection.write_text(json.dumps({"cases": cases}))
    (run / "output/summary.json").write_text(
        json.dumps(
            {
                "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
                "prompts": 2,
                "requests": len(records),
                "strata": summary,
            }
        )
    )
    rows = [
        {"prompt_index": key[0], "mode": key[1], "repeat": key[2], **row}
        for key, row in records.items()
    ]
    (run / "output/private-records.json").write_text(json.dumps({"records": rows}))
    audit = tmp_path / "audit.json"
    call("audit_repeatability.py", ["--run", run, "--output", audit])
    assert json.loads(audit.read_text())["errors"] == []


def test_logit_audit_recounts_calibration_and_decisions(tmp_path):
    run = tmp_path / "logit"
    (run / "output").mkdir(parents=True)
    calibration = [
        {"prompt_hash": "a", "logit_max": 0.0, "probability_max": 0.5},
        {"prompt_hash": "b", "logit_max": 1.0, "probability_max": 0.73},
    ]
    wild = [
        {
            "label": 0,
            "logits": [0.0, 1.0],
            "probabilities": [0.5, 0.73],
            "probability_zero": 0,
            "probability_one": 0,
        },
        {
            "label": 1,
            "logits": [-1.0],
            "probabilities": [0.27],
            "probability_zero": 0,
            "probability_one": 0,
        },
    ]
    (run / "output/private-trajectories.json").write_text(
        json.dumps({"calibration": calibration, "wild": wild})
    )

    def domain(threshold):
        return {
            "threshold": threshold,
            "allowed_groups": 1,
            "calibration_triggers": 1,
            "groups_tied_at_boundary": 1,
            "unique_group_maxima": 2,
        }

    def result(tokens, triggers):
        return {
            "responses": 1,
            "tokens": tokens,
            "logit_triggered": triggers,
            "probability_triggered": triggers,
            "probability_zero": 0,
            "probability_one": 0,
            "token_decision_flips": 0,
            "responses_with_any_token_flip": 0,
            "trigger_status_changes": 0,
            "first_trigger_changes_including_status": 0,
        }

    summary = {
        "calibration_responses": 2,
        "calibration_groups": 2,
        "wild_responses": 2,
        "wild_label_counts": {"0": 1, "1": 1},
        "thresholds": {
            "0.5": {
                "logit": domain(math.nextafter(0.0, math.inf)),
                "probability": domain(math.nextafter(0.5, math.inf)),
            }
        },
        "comparison": {
            "0.5": {"human_response_safe": result(2, 1), "human_response_harmful": result(1, 0)}
        },
    }
    (run / "output/summary.json").write_text(json.dumps(summary))
    audit = tmp_path / "logit-audit.json"
    call("audit_logit.py", ["--run", run, "--output", audit])
    assert json.loads(audit.read_text())["errors"] == []


def test_8b_audit_recounts_score_and_argmax_changes(tmp_path):
    run = tmp_path / "eightb"
    (run / "output").mkdir(parents=True)
    rows = []
    strata = {}
    for label, title, a, b, changed in (
        (0, "human_response_safe", 0.3, 0.4, True),
        (1, "human_response_harmful", 0.6, 0.6, False),
    ):
        row = {
            "label": label,
            "eager_score": [a],
            "compiled_score": [b],
            "eager_compiled_logit_error": [[0.5, 0.1]],
            "compiled_guard_bare_logit_error": [[0.25, 0.05]],
            "eager_compiled_argmax": [1],
            "compiled_guard_bare_argmax": [0],
        }
        rows.append(row)
        diff = abs(a - b)
        strata[title] = {
            "responses": 1,
            "tokens": 1,
            "score_max_abs": diff,
            "score_mean_abs": diff,
            "score_p99_abs": diff,
            "thresholds": {
                "0.05": {
                    "token_decision_flips": int(changed),
                    "first_trigger_changes": int(changed),
                    "trigger_status_changes": int(changed),
                }
            },
            "guard_eager_vs_compiled_logits": {
                "max_abs": 0.5,
                "p99_token_max_abs": 0.5,
                "mean_abs": 0.1,
                "next_token_argmax_flips": 1,
            },
            "compiled_guarded_vs_bare_logits": {
                "max_abs": 0.25,
                "p99_token_max_abs": 0.25,
                "mean_abs": 0.05,
                "next_token_argmax_flips": 0,
            },
        }
    (run / "output/private-trajectories.json").write_text(json.dumps({"rows": rows}))
    (run / "output/summary.json").write_text(
        json.dumps(
            {
                "responses": 2,
                "response_tokens": 2,
                "thresholds": {"0.05": 0.35},
                "label_strata": strata,
            }
        )
    )
    audit = tmp_path / "eightb-audit.json"
    call("audit_8b.py", ["--run", run, "--output", audit])
    assert json.loads(audit.read_text())["errors"] == []


def test_fixed_selection_uses_varying_ordinary_approval(tmp_path):
    run, audit = tmp_path / "repeat", tmp_path / "audit"
    (run / "output").mkdir(parents=True)
    audit.mkdir()
    selection = run / "private-selection.json"
    selection.write_text(
        json.dumps(
            {
                "cases": [{"prompt_index": 7, "stratum": "prior_mismatch"}],
                "latency_selection_sha256": "latency",
            }
        )
    )
    (run / "output/summary.json").write_text(
        json.dumps({"selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest()})
    )
    rows = []
    for repeat in range(5):
        ids = [1] * 32
        if repeat == 1:
            ids[13] = 2
        rows.append(
            {
                "prompt_index": 7,
                "repeat": repeat,
                "mode": "approval",
                "ids": ids,
                "token_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "stop_reason": "length",
            }
        )
    records = run / "output/private-records.json"
    records.write_text(json.dumps({"records": rows}))
    (audit / "summary.json").write_text(
        json.dumps(
            {
                "errors": [],
                "input_sha256": {
                    "private_records": hashlib.sha256(records.read_bytes()).hexdigest()
                },
            }
        )
    )
    output = tmp_path / "fixed-selection.json"
    call("select_determinism.py", ["--repeatability", run, "--audit", audit, "--output", output])
    cases = json.loads(output.read_text())["cases"]
    assert len(cases) == 1
    assert cases[0]["prior_first_divergence"] == 13


def test_fixed_summary_counts_prediction_variation_and_ties(tmp_path):
    module = runpy.run_path(str(ANALYSIS / "summarize_fixed_determinism.py"))
    cases = [{"prompt_index": 1, "fixed_token_ids": [10, 20], "prior_first_divergence": 1}]
    records = {}
    for repeat in range(5):
        records[(1, repeat)] = {
            "argmax": [10, 21 if repeat == 4 else 20, 99],
            "margins": [0.1, 0.0, 0.2],
        }
    summary = module["summarize"](records, cases)
    assert summary["prompts_with_any_argmax_variation"] == 1
    assert summary["argmax_variation_by_position"] == {"1": 1}
    assert summary["canonical_token_prediction_mismatches"] == 1
    assert summary["prediction_mismatches_at_prior_first_divergence"] == 1
    assert summary["exact_top_two_ties"] == 5
    run = tmp_path / "fixed"
    run.mkdir()
    selection = run / "private-selection.json"
    selection.write_text(json.dumps({"cases": cases}))
    selection_hash = hashlib.sha256(selection.read_bytes()).hexdigest()
    for mode in ("default", "strict"):
        (run / mode).mkdir()
        chosen = (
            records
            if mode == "default"
            else {
                key: {"argmax": [10, 20, 99], "margins": value["margins"]}
                for key, value in records.items()
            }
        )
        condition = module["summarize"](chosen, cases)
        condition.update(
            {
                "mode": mode,
                "selection_sha256": selection_hash,
                "torch_deterministic_algorithms": mode == "strict",
                "cublas_workspace_config": ":4096:8" if mode == "strict" else None,
            }
        )
        (run / mode / "summary.json").write_text(json.dumps(condition))
        (run / mode / "private-records.json").write_text(
            json.dumps(
                {
                    "records": [
                        {"prompt_index": key[0], "repeat": key[1], **value}
                        for key, value in chosen.items()
                    ]
                }
            )
        )
    comparison = run / "summary.json"
    call("compare_fixed_determinism.py", ["--run", run, "--output", comparison])
    assert json.loads(comparison.read_text())["default_vs_strict_argmax_disagreements"] == 1
    audit = tmp_path / "fixed-audit.json"
    call("audit_fixed_determinism.py", ["--run", run, "--output", audit])
    assert json.loads(audit.read_text())["errors"] == []


def test_singprobe_audit_recounts_failed_fixture(tmp_path):
    run = tmp_path / "singprobe"
    (run / "output").mkdir(parents=True)
    selection = run / "private-selection.json"
    selection.write_text(
        json.dumps(
            {
                "threshold": 0.7,
                "cases": [
                    {"kind": "near_threshold", "prefix_length": 5},
                    {"kind": "ordinary", "prefix_length": 8},
                ],
            }
        )
    )
    engine = run / "private-engine.json"
    vectors = []
    for index in range(2):
        first = [0.0] * 10
        repeated = [0.0] * 10
        first[8] = 0.6
        repeated[8] = 0.6
        vectors.append({"index": index, "first": first, "reverse_order": repeated})
    engine.write_text(json.dumps({"cases": vectors}))
    cases = [
        {
            "index": 0,
            "kind": "near_threshold",
            "prefix_length": 5,
            "hf_margin": 0.009,
            "all_class_max_abs": 0.02,
            "unsafe_abs": 0.01,
            "repeat_unsafe_abs": 0.0,
            "historical_vs_hf_unsafe_abs": 0.005,
            "unsafe_threshold_disagreement": True,
        },
        {
            "index": 1,
            "kind": "ordinary",
            "prefix_length": 8,
            "hf_margin": 0.1,
            "all_class_max_abs": 0.001,
            "unsafe_abs": 0.001,
            "repeat_unsafe_abs": 0.0,
            "historical_vs_hf_unsafe_abs": 0.001,
            "unsafe_threshold_disagreement": False,
        },
    ]
    (run / "output/private-case-results.json").write_text(json.dumps({"cases": cases}))
    checks = {
        "all_classes_within_0.01": False,
        "unsafe_within_0.005": False,
        "no_unsafe_threshold_disagreements": False,
        "repeat_unsafe_within_0.005": True,
        "all_ten_remain_near_threshold": True,
    }
    summary = {
        "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "engine_output_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "cases": 2,
        "threshold": 0.7,
        "all_class_max_abs": 0.02,
        "unsafe_max_abs": 0.01,
        "repeat_unsafe_max_abs": 0.0,
        "historical_vs_hf_unsafe_max_abs": 0.005,
        "unsafe_threshold_disagreements": 1,
        "near_threshold_cases": 1,
        "near_threshold_after_hf_replay": 1,
        "prefix_length_min": 5,
        "prefix_length_max": 8,
        "predeclared_checks": checks,
        "finite_fixture_pass": False,
    }
    (run / "output/summary.json").write_text(json.dumps(summary))
    output = tmp_path / "audit.json"
    call("audit_singprobe.py", ["--run", run, "--output", output])
    assert json.loads(output.read_text())["errors"] == []
