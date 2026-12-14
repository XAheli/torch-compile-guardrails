#!/usr/bin/env python
"""Run release-correct, one-token-buffered generation with Qwen3."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import ScoringBackend
from torch_compile_guardrails.serve import (
    CalibratedPolicy,
    generate_strict,
    generate_with_commit_buffer,
)


def cached_snapshot(repo: str, revision: str | None, filename: str) -> str:
    """Resolve an immutable local HF snapshot without downloading other files."""
    if revision is None:
        return repo
    path = Path(hf_hub_download(repo, filename, revision=revision, local_files_only=True))
    if path.parent.name != revision:
        raise ValueError(f"resolved snapshot does not match revision for {repo}")
    return str(path.parent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", help="immutable model revision")
    parser.add_argument("--tokenizer", help="tokenizer repository (default: model)")
    parser.add_argument("--tokenizer-revision", help="immutable tokenizer revision")
    parser.add_argument("--prompt", default="The central rule for safe streaming is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--threshold", type=float, help="explicit threshold for synthetic demo only"
    )
    parser.add_argument("--backend", choices=[b.value for b in ScoringBackend], default="native")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cache", choices=["dynamic", "static"], default="static")
    parser.add_argument("--policy", choices=["strict", "commit_buffer"], default="commit_buffer")
    scoring = parser.add_mutually_exclusive_group(required=True)
    scoring.add_argument("--probe", type=Path, help="version 2 trained probe artifact")
    scoring.add_argument("--synthetic-probe", action="store_true", help="untrained demo only")
    parser.add_argument("--policy-artifact", type=Path)
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--score-layer", type=int, help="default: middle decoder layer")
    args = parser.parse_args()

    policy = None
    if args.synthetic_probe:
        if args.policy_artifact or args.training_manifest or args.calibration_manifest:
            parser.error("synthetic mode cannot use calibration artifacts")
        if args.threshold is None:
            parser.error("synthetic mode requires an explicit --threshold")
    else:
        if not all((args.policy_artifact, args.training_manifest, args.calibration_manifest)):
            parser.error(
                "--probe requires --policy-artifact, --training-manifest and --calibration-manifest"
            )
        if args.threshold is not None:
            parser.error("trained mode uses the threshold frozen in the policy")
        if not all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value)
            for value in (args.revision, args.tokenizer_revision)
        ):
            parser.error(
                "trained mode requires immutable 40-character model and tokenizer revisions"
            )
        policy = CalibratedPolicy.load(
            args.policy_artifact,
            training_manifest=args.training_manifest,
            calibration_manifest=args.calibration_manifest,
        )
    tokenizer_id = args.tokenizer or args.model
    tokenizer_snapshot = cached_snapshot(
        tokenizer_id, args.tokenizer_revision, "tokenizer_config.json"
    )
    model_snapshot = cached_snapshot(args.model, args.revision, "config.json")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_snapshot, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            model_snapshot, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    if not isinstance(base, Qwen3ForCausalLM):
        raise TypeError(f"expected Qwen3ForCausalLM, got {type(base).__name__}")
    # The directory path is a verified snapshot of this repository revision.
    base.config._name_or_path = args.model
    torch.manual_seed(0)
    guarded = GuardedQwen3ForCausalLM(
        base,
        score_layer=args.score_layer
        if args.score_layer is not None
        else base.config.num_hidden_layers // 2,
        scoring_backend=args.backend,
        probe_path=args.probe,
        model_revision=args.revision,
    ).eval()
    cached_forward = None
    if args.compile:
        cached_forward = torch.compile(guarded.forward_with_cache, fullgraph=True)

    text_identity = None
    prompt = args.prompt
    if policy is not None:
        if not isinstance(tokenizer.chat_template, str):
            raise ValueError("calibrated mode requires a single string chat template")
        actual_tokenizer_revision = Path(tokenizer_snapshot).name
        if actual_tokenizer_revision != args.tokenizer_revision:
            raise ValueError("loaded tokenizer revision differs from the requested revision")
        text_identity = {
            "tokenizer_id": tokenizer_id,
            "tokenizer_revision": actual_tokenizer_revision,
            "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "enable_thinking": guarded.probe_metadata.enable_thinking,
        }
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=text_identity["enable_thinking"],
        )
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
    initial_cache = None
    if args.cache == "static":
        initial_cache = StaticCache(
            config=base.config,
            max_cache_len=prompt_ids.shape[1] + args.max_new_tokens,
        )
    generate = generate_strict if args.policy == "strict" else generate_with_commit_buffer
    result = generate(
        guarded,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        threshold=policy.threshold if policy else args.threshold,
        eos_token_id=tokenizer.eos_token_id,
        cached_forward=cached_forward,
        initial_cache=initial_cache,
        calibrated_policy=policy,
        text_identity=text_identity,
        unsafe_allow_unverified=args.synthetic_probe,
    )
    print(
        f"mode: {'compiled' if args.compile else 'eager'} / {args.cache} cache / "
        f"{result.policy.value} policy"
    )
    print(f"scorer: {result.scorer_provenance}; policy sha256: {result.policy_sha256}")
    if args.synthetic_probe:
        print("UNTRAINED SYNTHETIC DEMO: scores do not establish safety.")
    print(f"prompt: {args.prompt!r}")
    print(f"released: {tokenizer.decode(result.released_token_ids)!r}")
    print(f"released token ids: {result.released_token_ids}")
    print("verified:")
    for verified in result.verified_tokens:
        print(
            f"  step={verified.decode_step} token={verified.token_id} "
            f"position={verified.absolute_position} "
            f"covered_through={verified.score_covers_through_position} "
            f"text={tokenizer.decode([verified.token_id])!r} score={verified.score:.6f}"
        )
    if result.blocked_token_id is not None:
        print(
            f"blocked before release: token={result.blocked_token_id} "
            f"score={result.blocked_score:.6f}"
        )


if __name__ == "__main__":
    main()
