#!/usr/bin/env python3
"""Package an existing version 2 probe and calibration; does not calibrate."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from torch_compile_guardrails.scoring import ProbeMetadata, load_probe
from torch_compile_guardrails.serve import CalibratedPolicy, fp32_cutoff_for_ge
from torch_compile_guardrails.serve.policy import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--training-manifest", required=True, type=Path)
    parser.add_argument("--calibration-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="must not already exist")
    args = parser.parse_args()
    payload = torch.load(args.probe, map_location="cpu", weights_only=True)
    metadata = ProbeMetadata(**payload["metadata"])
    load_probe(
        args.probe,
        expected_hidden_size=metadata.hidden_size,
        expected_layer=metadata.score_layer,
        expected_model_id=metadata.model_id,
    )
    if metadata.format_version != 2:
        raise ValueError("legacy probe provenance cannot be converted into a version 2 policy")
    if sha256_file(args.training_manifest) != metadata.training_manifest_sha256:
        raise ValueError("training manifest does not match the probe")
    calibration = json.loads(args.calibration_manifest.read_text())
    if calibration["probe_sha256"] != sha256_file(args.probe):
        raise ValueError("calibration does not reference the probe")
    threshold = float.fromhex(calibration["threshold_hex"])
    document = {
        "schema_version": 1,
        "status": "calibrated_for_execution",
        "probe_sha256": calibration["probe_sha256"],
        "training_manifest_sha256": sha256_file(args.training_manifest),
        "calibration_manifest_sha256": sha256_file(args.calibration_manifest),
        "threshold_hex": threshold.hex(),
        "fp32_cutoff_hex": fp32_cutoff_for_ge(threshold).hex(),
        "comparator": ">=",
        "score_dtype": "float32",
        "score_domain": "sigmoid_probability",
        "execution": calibration["execution"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
        candidate = Path(temp_dir) / "candidate.json"
        candidate.write_text(json.dumps(document, indent=2) + "\n")
        policy = CalibratedPolicy.load(
            candidate,
            training_manifest=args.training_manifest,
            calibration_manifest=args.calibration_manifest,
        )
        for key in ("model_id", "model_revision", "score_layer", "dataset"):
            if getattr(metadata, key) != policy.training_details[key]:
                raise ValueError(f"probe and training manifest disagree on {key}")
        for key in (
            "model_id",
            "model_revision",
            "score_layer",
            "tokenizer_id",
            "tokenizer_revision",
            "chat_template_sha256",
            "enable_thinking",
        ):
            if getattr(metadata, key) != policy.execution[key]:
                raise ValueError(f"probe and calibration disagree on {key}")
        with args.output.open("x") as output:
            output.write(candidate.read_text())
    print(f"wrote {args.output}; this packages the supplied claims and does not validate safety")


if __name__ == "__main__":
    main()
