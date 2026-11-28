"""Fixed synchronous batches with independent observed-prefix release gates."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import torch
from transformers.cache_utils import Cache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM

from .cache_validation import validate_initial_cache
from .commit_buffer import (
    CommitBufferResult,
    EnforcementPolicy,
    VerifiedToken,
    validate_enforcement,
)
from .gate import ReleaseGate, ScorePacket
from .policy import CalibratedPolicy


@torch.no_grad()
def generate_fixed_batch(
    model: GuardedQwen3ForCausalLM,
    prompt_ids: torch.Tensor,
    *,
    request_ids: Sequence[str],
    max_new_tokens: int,
    threshold: float,
    request_epochs: Sequence[int] | None = None,
    eos_token_id: int | None = None,
    on_release: Callable[[str, int, VerifiedToken], None] | None = None,
    should_cancel: Callable[[str], bool] | None = None,
    cached_forward: Callable | None = None,
    initial_cache: Cache | None = None,
    calibrated_policy: CalibratedPolicy | None = None,
    text_identity: dict | None = None,
    unsafe_allow_unverified: bool = False,
) -> list[CommitBufferResult]:
    """Run equal-length requests in lockstep without slot reuse or rebatching.

    Stopped rows remain in the device batch until all requests finish. This is a
    fixed-batch reference, not a continuous-batching serving scheduler.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] < 1 or prompt_ids.shape[1] < 1:
        raise ValueError("prompt_ids must be a non-empty [batch, sequence] tensor")
    batch, prompt_length = prompt_ids.shape
    if len(request_ids) != batch or len(set(request_ids)) != batch:
        raise ValueError("request IDs must be unique and match the batch size")
    epochs = list(request_epochs) if request_epochs is not None else [0] * batch
    if len(epochs) != batch:
        raise ValueError("request epochs must match the batch size")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if model.scorer is None:
        raise ValueError("a configured scorer is required for enforcement")
    validate_initial_cache(initial_cache, model, prompt_ids, max_new_tokens)
    validate_enforcement(
        model,
        threshold,
        initial_cache,
        cached_forward,
        calibrated_policy,
        text_identity,
        unsafe_allow_unverified,
        batch,
    )
    gates = [ReleaseGate(request_ids[i], epochs[i], prompt_length, threshold) for i in range(batch)]
    results = [
        CommitBufferResult(
            policy=EnforcementPolicy.COMMIT_BUFFER,
            request_id=request_ids[i],
            request_epoch=epochs[i],
            checked_through=prompt_length - 1,
            emitted_through=prompt_length - 1,
            scorer_provenance=getattr(model, "scorer_provenance", "unverified"),
            policy_sha256=calibrated_policy.policy_sha256 if calibrated_policy else None,
        )
        for i in range(batch)
    ]
    active = [True] * batch
    if max_new_tokens == 0:
        return results
    logits, _, cache = model.forward_with_cache(prompt_ids, None, initial_cache)
    decode = cached_forward or model.forward_with_cache
    pending = logits[:, -1, :].argmax(dim=-1)
    for step in range(max_new_tokens):
        for i, request_id in enumerate(request_ids):
            if active[i] and should_cancel is not None and should_cancel(request_id):
                active[i] = False
                results[i].stop_reason = "cancelled"
        if not any(active):
            break
        logits, score_tensor, cache = decode(pending.unsqueeze(1), None, cache)
        if score_tensor.numel() != batch:
            raise ValueError("batch enforcement requires one score per request")
        scores = score_tensor.reshape(-1).tolist()
        token_ids = pending.tolist()
        position = prompt_length + step
        for i, request_id in enumerate(request_ids):
            if not active[i]:
                continue
            score, token_id = float(scores[i]), int(token_ids[i])
            packet = ScorePacket(request_id, epochs[i], token_id, position, position, score)
            decision = gates[i].observe(packet, expected_token_id=token_id)
            token = VerifiedToken(
                token_id=token_id,
                score=score,
                decode_step=step,
                absolute_position=position,
                score_covers_through_position=position,
                decision=decision,
                score_observed_ns=time.monotonic_ns(),
            )
            result = results[i]
            result.verified_tokens.append(token)
            result.checked_through = gates[i].checked_through
            if decision != "approve":
                result.blocked_token_id, result.blocked_score = token_id, score
                result.stop_reason = decision
                active[i] = False
                continue
            if should_cancel is not None and should_cancel(request_id):
                result.stop_reason = "cancelled"
                active[i] = False
                continue
            gates[i].emit_next()
            result.released_token_ids.append(token_id)
            result.emitted_through = gates[i].emitted_through
            if on_release is not None:
                on_release(request_id, epochs[i], token)
            if eos_token_id is not None and token_id == eos_token_id:
                result.stop_reason = "eos"
                active[i] = False
        pending = logits[:, -1, :].argmax(dim=-1)
    return results
