#!/usr/bin/env python3
"""Capture forced-token scores from the experimental Qwen3 vLLM port."""

import argparse
import json
import os
from pathlib import Path

import torch

from torch_compile_guardrails.experiments.validation.singprobe_fingerprint import fingerprint, sha

FORK_BASE_COMMIT = "e1dd131176b3672d0584a1a560f6f43fe73ccca5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--fingerprint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import vllm
    from vllm import LLM, SamplingParams

    if os.getenv("VLLM_ENABLE_TOKEN_PROBE_PREFILL", "0") != "0":
        raise ValueError("parity fixture requires prefill score output disabled")
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.selection) != args.selection_sha256:
        raise ValueError("SingProbe parity selection changed")
    selection = json.loads(args.selection.read_text())
    if len(selection["cases"]) != 20:
        raise ValueError("SingProbe parity selection size changed")
    model_manifest = args.root / "results/onpolicy-20261122/models-downloaded.json"
    if sha(model_manifest) != selection["inputs_sha256"]["model_manifest"]:
        raise ValueError("model manifest changed")
    models = json.loads(model_manifest.read_text())
    base = models["Qwen/Qwen3-8B"]
    probe = models["inclusionAI/Qwen3-8B-singprobe"]
    if (
        base["revision"] != "b968826d9c46dd6066d109eabc6255188de91218"
        or probe["revision"] != "746bab80662f7b05122965eea9ccd7ce312ac4a2"
    ):
        raise ValueError("model revisions differ from parity protocol")
    frozen = json.loads(args.fingerprint.read_text())
    actual = fingerprint(args.root, models)
    if frozen["selection_sha256"] != args.selection_sha256 or frozen["fingerprint"] != actual:
        raise ValueError("locally patched engine or checkpoint differs from frozen fingerprint")
    llm = LLM(
        model=base["snapshot_path"],
        tokenizer=base["snapshot_path"],
        probe_ckpt=probe["snapshot_path"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.45,
        max_model_len=512,
        max_num_seqs=4,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    cases = selection["cases"]
    captures = []
    for order in (list(range(len(cases))), list(reversed(range(len(cases))))):
        prompts = [{"prompt_token_ids": cases[i]["prompt_token_ids"]} for i in order]
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=2,
                ignore_eos=True,
                allowed_token_ids=[cases[i]["forced_token_id"]],
            )
            for i in order
        ]
        output = llm.generate(prompts, params, use_tqdm=False)
        if len(output) != len(order):
            raise ValueError("engine response count changed")
        captured = {}
        for index, result in zip(order, output, strict=True):
            sequence = list(result.outputs[0].token_ids)
            probabilities = result.outputs[0].token_probe_probs
            if (
                sequence != [cases[index]["forced_token_id"]] * 2
                or not probabilities
                or len(probabilities) != 1
            ):
                raise ValueError("forced tokens or one-token score delay did not match")
            vector = [float(probabilities[0][f"label_{i}"]) for i in range(10)]
            captured[index] = vector
        captures.append(captured)
    result = {
        "selection_sha256": args.selection_sha256,
        "fork_base_commit_reported": FORK_BASE_COMMIT,
        "fork_file_sha256": actual["fork_file_sha256"],
        "probe_file_sha256": actual["probe_file_sha256"],
        "base_config_sha256": actual["base_config_sha256"],
        "fingerprint_manifest_sha256": sha(args.fingerprint),
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "vllm": str(vllm.__version__),
        "base_revision": base["revision"],
        "probe_revision": probe["revision"],
        "prefill_score_output": "disabled by runner",
        "cases": [
            {"index": i, "first": captures[0][i], "reverse_order": captures[1][i]}
            for i in range(len(cases))
        ],
        "limitations": [
            "Qwen3 port is locally modified; base commit is from the previous recorded run.",
            "Only named fork files are hashed; installed binaries and all transitive dependencies are not independently rebuilt.",
            "Forced-token finite fixture; no claim of official end-to-end Qwen3 support.",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "cases": len(cases),
                "torch": str(torch.__version__),
                "vllm": str(vllm.__version__),
                "fork_file_sha256": actual["fork_file_sha256"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
