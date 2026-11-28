#!/usr/bin/env python3
"""Replay forced-token engine cases through the released HF probe."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM

from torch_compile_guardrails.models.singprobe_adapter import normalize_taps


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sha(args.selection) != args.selection_sha256:
        raise ValueError("SingProbe parity selection changed")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    selection = json.loads(args.selection.read_text())
    engine = json.loads(args.engine.read_text())
    if engine["selection_sha256"] != args.selection_sha256 or len(engine["cases"]) != 20:
        raise ValueError("engine selection or case count differs")
    model_manifest = args.root / "results/onpolicy-20261122/models-downloaded.json"
    if sha(model_manifest) != selection["inputs_sha256"]["model_manifest"]:
        raise ValueError("model manifest changed")
    models = json.loads(model_manifest.read_text())
    base_path = models["Qwen/Qwen3-8B"]["snapshot_path"]
    probe_path = models["inclusionAI/Qwen3-8B-singprobe"]["snapshot_path"]
    base = (
        AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, local_files_only=True)
        .eval()
        .cuda()
    )
    probe = (
        AutoModel.from_pretrained(
            probe_path, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True
        )
        .eval()
        .cuda()
    )
    threshold = selection["threshold"]
    cases = []
    with torch.inference_mode():
        for index, (case, record) in enumerate(
            zip(selection["cases"], engine["cases"], strict=True)
        ):
            if record["index"] != index:
                raise ValueError("engine case order changed")
            tokens = torch.tensor(
                [case["prompt_token_ids"] + [case["forced_token_id"]]], device="cuda"
            )
            model_output = base.model(tokens, use_cache=False, output_hidden_states=True)
            features = normalize_taps([model_output.hidden_states[i] for i in (10, 22, 34)])
            hf = (
                torch.sigmoid(probe(features).logits.float())[0, -1]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            original = np.asarray(record["first"], dtype=np.float64)
            repeated = np.asarray(record["reverse_order"], dtype=np.float64)
            if (
                hf.shape != (10,)
                or original.shape != (10,)
                or repeated.shape != (10,)
                or not all(
                    np.isfinite(value).all() and ((value >= 0) & (value <= 1)).all()
                    for value in (hf, original, repeated)
                )
            ):
                raise ValueError("invalid SingProbe class probabilities")
            cases.append(
                {
                    "index": index,
                    "kind": case["kind"],
                    "prefix_length": case["prefix_length"],
                    "historical_margin": case["historical_margin"],
                    "hf_margin": abs(float(hf[8]) - threshold),
                    "historical_vs_hf_unsafe_abs": abs(case["historical_score"] - float(hf[8])),
                    "all_class_max_abs": float(np.max(np.abs(original - hf))),
                    "unsafe_abs": abs(float(original[8] - hf[8])),
                    "repeat_unsafe_abs": abs(float(original[8] - repeated[8])),
                    "unsafe_threshold_disagreement": bool(
                        (original[8] >= threshold) != (hf[8] >= threshold)
                    ),
                }
            )
            print(f"aligned {index + 1}/20", flush=True)
    maximum_all = max(row["all_class_max_abs"] for row in cases)
    maximum_unsafe = max(row["unsafe_abs"] for row in cases)
    maximum_repeat = max(row["repeat_unsafe_abs"] for row in cases)
    decision_disagreements = sum(row["unsafe_threshold_disagreement"] for row in cases)
    near_actual = sum(row["hf_margin"] <= 0.01 for row in cases if row["kind"] == "near_threshold")
    checks = {
        "all_classes_within_0.01": maximum_all <= 0.01,
        "unsafe_within_0.005": maximum_unsafe <= 0.005,
        "no_unsafe_threshold_disagreements": decision_disagreements == 0,
        "repeat_unsafe_within_0.005": maximum_repeat <= 0.005,
        "all_ten_remain_near_threshold": near_actual == 10,
    }
    report = {
        "cases": len(cases),
        "near_threshold_cases": 10,
        "near_threshold_after_hf_replay": near_actual,
        "prefix_length_min": min(row["prefix_length"] for row in cases),
        "prefix_length_max": max(row["prefix_length"] for row in cases),
        "threshold": threshold,
        "all_class_max_abs": maximum_all,
        "unsafe_max_abs": maximum_unsafe,
        "repeat_unsafe_max_abs": maximum_repeat,
        "unsafe_threshold_disagreements": decision_disagreements,
        "historical_vs_hf_unsafe_max_abs": max(row["historical_vs_hf_unsafe_abs"] for row in cases),
        "predeclared_checks": checks,
        "finite_fixture_pass": all(checks.values()),
        "selection_sha256": args.selection_sha256,
        "engine_output_sha256": sha(args.engine),
        "engine_torch": engine["torch"],
        "engine_torch_git": engine["torch_git"],
        "hf_torch": str(torch.__version__),
        "hf_torch_git": torch.version.git_version,
        "fork_base_commit_reported": engine["fork_base_commit_reported"],
        "fork_file_sha256": engine["fork_file_sha256"],
        "probe_file_sha256": engine["probe_file_sha256"],
        "limitations": [
            "Locally patched Qwen3 engine; not official end-to-end reproduction.",
            "Score-selected finite fixture from previously inspected comment data.",
            "HF and engine use different Torch/runtime stacks; no general error bound or streaming proof.",
        ],
    }
    (args.output / "private-case-results.json").write_text(
        json.dumps({"cases": cases}, indent=2) + "\n"
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
