"""Test that an attested policy cannot silently migrate to another execution."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import ProbeMetadata, save_probe
from torch_compile_guardrails.serve import CalibratedPolicy, generate_with_commit_buffer
from torch_compile_guardrails.serve.policy import runtime_identity, sha256_file
from torch_compile_guardrails.serve.threshold import fp32_cutoff_for_ge

from .test_commit_buffer import _guarded_model
from .test_qwen3 import _tiny_qwen3


def artifacts(tmp_path):
    train, calibration = tmp_path / "train.json", tmp_path / "calibration.json"
    train.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "probe_training",
                "model_id": "test/tiny",
                "model_revision": "a" * 40,
                "score_layer": 0,
                "dataset": "test-only",
                "training_groups": 5,
                "training_data_sha256": "c" * 64,
                "training_code_sha256": "d" * 64,
            }
        )
    )
    config_model = _tiny_qwen3()
    config_model.config._name_or_path = "test/tiny"
    config_model.config._commit_hash = "a" * 40
    text = {
        "tokenizer_id": "test/tokenizer",
        "tokenizer_revision": "b" * 40,
        "chat_template_sha256": hashlib.sha256(b"test template").hexdigest(),
        "enable_thinking": False,
    }
    metadata = ProbeMetadata(
        model_id="test/tiny",
        model_revision="a" * 40,
        score_layer=0,
        hidden_size=64,
        dataset="test-only",
        format_version=2,
        tap_semantics="post_decoder_block",
        normalization="none",
        score_dtype="float32",
        score_domain="sigmoid_probability",
        label_semantics="test-only",
        training_manifest_sha256=sha256_file(train),
        **text,
    )
    probe = tmp_path / "probe.pt"
    save_probe(probe, torch.zeros(64), torch.zeros(()), metadata)
    model = GuardedQwen3ForCausalLM(config_model, score_layer=0, probe_path=probe)
    threshold = 0.5000000000000001
    execution = runtime_identity(model, None, None) | text
    calibration.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "threshold_calibration",
                "probe_sha256": sha256_file(probe),
                "execution": execution,
                "threshold_hex": threshold.hex(),
                "source": "test-only",
                "source_revision": "test-only",
                "calibration_groups": 5,
                "score_trace_sha256": "e" * 64,
                "target_false_interruption_rate": 0.05,
                "method": "test-only",
            }
        )
    )
    document = {
        "schema_version": 1,
        "status": "calibrated_for_execution",
        "probe_sha256": sha256_file(probe),
        "training_manifest_sha256": sha256_file(train),
        "calibration_manifest_sha256": sha256_file(calibration),
        "threshold_hex": threshold.hex(),
        "fp32_cutoff_hex": fp32_cutoff_for_ge(threshold).hex(),
        "comparator": ">=",
        "score_dtype": "float32",
        "score_domain": "sigmoid_probability",
        "execution": execution,
    }
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(document))

    def load():
        return CalibratedPolicy.load(
            policy_path, training_manifest=train, calibration_manifest=calibration
        )

    return model, text, threshold, document, policy_path, train, calibration, load


def test_untrained_default_requires_explicit_research_mode():
    emitted = []
    with pytest.raises(ValueError, match="calibrated policy"):
        generate_with_commit_buffer(
            _guarded_model(),
            torch.tensor([[1, 2]]),
            max_new_tokens=1,
            threshold=1.0,
            on_release=emitted.append,
        )
    assert not emitted


def test_valid_policy_round_trip_and_runtime_binding(tmp_path):
    model, text, threshold, _, _, _, _, load = artifacts(tmp_path)
    policy = load()
    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 2]]),
        max_new_tokens=0,
        threshold=threshold,
        calibrated_policy=policy,
        text_identity=text,
    )
    assert result.scorer_provenance == "artifact_v2"
    assert result.policy_sha256 == policy.policy_sha256
    with pytest.raises(TypeError):
        policy.execution["score_layer"] = 1
    with pytest.raises(ValueError, match="threshold"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=0,
            threshold=0.5,
            calibrated_policy=policy,
            text_identity=text,
        )
    with pytest.raises(ValueError, match="chat_template_sha256"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=0,
            threshold=threshold,
            calibrated_policy=policy,
            text_identity={**text, "chat_template_sha256": "c" * 64},
        )
    with torch.no_grad():
        model.scorer.weight[0] = 1
    with pytest.raises(ValueError, match="parameters changed"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=0,
            threshold=threshold,
            calibrated_policy=policy,
            text_identity=text,
        )


def test_calibrated_policy_releases_only_after_real_model_consumes_token(tmp_path):
    model, text, threshold, _, _, _, _, load = artifacts(tmp_path)
    events = []
    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=2,
        threshold=threshold,
        calibrated_policy=load(),
        text_identity=text,
        on_release=events.append,
    )
    assert len(events) == 2 and result.released_token_ids == [event.token_id for event in events]
    assert all(
        event.decision == "approve"
        and event.absolute_position == event.score_covers_through_position
        for event in events
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("score_layer", 1),
        ("torch_version", "different"),
        ("compiled_decode", True),
        ("cache_type", "static"),
    ],
)
def test_execution_mismatch_is_rejected(tmp_path, field, value):
    model, text, threshold, doc, path, _, calibration, load = artifacts(tmp_path)
    doc["execution"][field] = value
    cal = json.loads(calibration.read_text())
    cal["execution"][field] = value
    calibration.write_text(json.dumps(cal))
    doc["calibration_manifest_sha256"] = sha256_file(calibration)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mismatch|disagree"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=0,
            threshold=threshold,
            calibrated_policy=load(),
            text_identity=text,
        )


def test_changed_manifest_or_cutoff_rejected(tmp_path):
    _, _, _, doc, path, train, _, load = artifacts(tmp_path)
    original_training = train.read_text()
    train.write_text("changed")
    with pytest.raises(ValueError, match="training manifest"):
        load()
    train.write_text(original_training)
    doc["fp32_cutoff_hex"] = (0.5).hex()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="cutoff"):
        load()


def test_policy_packager_uses_existing_artifacts_and_refuses_overwrite(tmp_path):
    _, _, threshold, _, _, train, calibration, _ = artifacts(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "new-policy.json"
    argv = [
        sys.executable,
        str(repo / "scripts/create_calibrated_policy.py"),
        "--probe",
        str(tmp_path / "probe.pt"),
        "--training-manifest",
        str(train),
        "--calibration-manifest",
        str(calibration),
        "--output",
        str(output),
    ]
    env = {**os.environ, "PYTHONPATH": str(repo / "src")}
    completed = subprocess.run(argv, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    policy = CalibratedPolicy.load(
        output, training_manifest=train, calibration_manifest=calibration
    )
    assert policy.threshold == threshold
    before = output.read_bytes()
    assert subprocess.run(argv, env=env, capture_output=True).returncode != 0
    assert output.read_bytes() == before


def test_v2_rejects_missing_provenance_and_nonfinite_weights(tmp_path):
    meta = ProbeMetadata(
        model_id="test", score_layer=0, hidden_size=1, dataset="test", format_version=2
    )
    with pytest.raises(ValueError, match="version 2"):
        save_probe(tmp_path / "bad.pt", torch.zeros(1), torch.zeros(()), meta)
    meta = ProbeMetadata(model_id="test", score_layer=0, hidden_size=1, dataset="test")
    with pytest.raises(ValueError, match="finite"):
        save_probe(tmp_path / "bad.pt", torch.tensor([float("nan")]), torch.zeros(()), meta)
