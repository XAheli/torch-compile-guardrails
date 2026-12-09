"""Release-correct greedy generation policies for activation scores."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import torch
from transformers.cache_utils import Cache

from torch_compile_guardrails.models import GuardedCausalLM

from .cache_validation import validate_initial_cache
from .gate import ReleaseGate, ScorePacket
from .observation import observe_token_score
from .policy import CalibratedPolicy


class EnforcementPolicy(StrEnum):
    """When certified tokens cross the serving boundary."""

    STRICT = "strict"
    COMMIT_BUFFER = "commit_buffer"


@dataclass(frozen=True)
class VerifiedToken:
    token_id: int
    score: float
    decode_step: int
    absolute_position: int
    score_covers_through_position: int
    decision: str = "approve"
    score_observed_ns: int = 0


@dataclass
class CommitBufferResult:
    policy: EnforcementPolicy = EnforcementPolicy.COMMIT_BUFFER
    released_token_ids: list[int] = field(default_factory=list)
    verified_tokens: list[VerifiedToken] = field(default_factory=list)
    blocked_token_id: int | None = None
    blocked_score: float | None = None
    stop_reason: str = "length"
    request_id: str = ""
    request_epoch: int = 0
    checked_through: int = -1
    emitted_through: int = -1
    scorer_provenance: str = "unverified"
    policy_sha256: str | None = None
    observation_mode: str = "separate"


def _eos_token_ids(value: int | Sequence[int] | None) -> frozenset[int]:
    if value is None:
        ids = frozenset()
    elif type(value) is int:
        ids = frozenset((value,))
    elif isinstance(value, (tuple, list)):
        if any(type(token) is not int for token in value):
            raise ValueError("EOS token IDs must be non-negative integers")
        ids = frozenset(value)
    else:
        raise ValueError("EOS token IDs must be an integer or a list of integers")
    if any(token < 0 for token in ids):
        raise ValueError("EOS token IDs must be non-negative integers")
    return ids


@torch.no_grad()
def generate_with_commit_buffer(
    model: GuardedCausalLM,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    threshold: float,
    eos_token_id: int | Sequence[int] | None = None,
    cached_forward: Callable[
        [torch.Tensor, torch.Tensor | None, Cache | None],
        tuple[torch.Tensor, torch.Tensor, Cache],
    ]
    | None = None,
    initial_cache: Cache | None = None,
    on_release: Callable[[VerifiedToken], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    request_id: str | None = None,
    request_epoch: int = 0,
    calibrated_policy: CalibratedPolicy | None = None,
    text_identity: dict | None = None,
    unsafe_allow_unverified: bool = False,
    observation_mode: str = "separate",
) -> CommitBufferResult:
    """Release each token after a score covering that token passes policy."""
    return _generate_verified(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        threshold=threshold,
        eos_token_id=eos_token_id,
        cached_forward=cached_forward,
        initial_cache=initial_cache,
        on_release=on_release,
        should_cancel=should_cancel,
        request_id=request_id,
        request_epoch=request_epoch,
        calibrated_policy=calibrated_policy,
        text_identity=text_identity,
        unsafe_allow_unverified=unsafe_allow_unverified,
        observation_mode=observation_mode,
        policy=EnforcementPolicy.COMMIT_BUFFER,
    )


@torch.no_grad()
def generate_strict(
    model: GuardedCausalLM,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    threshold: float,
    eos_token_id: int | Sequence[int] | None = None,
    cached_forward: Callable[
        [torch.Tensor, torch.Tensor | None, Cache | None],
        tuple[torch.Tensor, torch.Tensor, Cache],
    ]
    | None = None,
    initial_cache: Cache | None = None,
    on_release: Callable[[VerifiedToken], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    request_id: str | None = None,
    request_epoch: int = 0,
    calibrated_policy: CalibratedPolicy | None = None,
    text_identity: dict | None = None,
    unsafe_allow_unverified: bool = False,
    observation_mode: str = "separate",
) -> CommitBufferResult:
    """Quarantine the complete response until every generated token passes."""
    return _generate_verified(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        threshold=threshold,
        eos_token_id=eos_token_id,
        cached_forward=cached_forward,
        initial_cache=initial_cache,
        on_release=on_release,
        should_cancel=should_cancel,
        request_id=request_id,
        request_epoch=request_epoch,
        calibrated_policy=calibrated_policy,
        text_identity=text_identity,
        unsafe_allow_unverified=unsafe_allow_unverified,
        observation_mode=observation_mode,
        policy=EnforcementPolicy.STRICT,
    )


def _generate_verified(
    model: GuardedCausalLM,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    threshold: float,
    eos_token_id: int | Sequence[int] | None,
    cached_forward: Callable[
        [torch.Tensor, torch.Tensor | None, Cache | None],
        tuple[torch.Tensor, torch.Tensor, Cache],
    ]
    | None,
    initial_cache: Cache | None,
    on_release: Callable[[VerifiedToken], None] | None,
    should_cancel: Callable[[], bool] | None,
    request_id: str | None,
    request_epoch: int,
    calibrated_policy: CalibratedPolicy | None,
    text_identity: dict | None,
    unsafe_allow_unverified: bool,
    observation_mode: str,
    policy: EnforcementPolicy,
) -> CommitBufferResult:
    """Shared decode engine with an explicit token-to-score coverage ledger."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("commit-buffer reference currently requires batch size one")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if prompt_ids.shape[1] == 0:
        raise ValueError("prompt must contain at least one token")
    if model.scorer is None:
        raise ValueError("a configured scorer is required for enforcement")
    eos_ids = _eos_token_ids(eos_token_id)
    if observation_mode not in ("separate", "packed"):
        raise ValueError("observation_mode must be separate or packed")
    if observation_mode == "packed" and not unsafe_allow_unverified:
        raise ValueError("packed observation is experimental and requires unverified research mode")
    validate_initial_cache(initial_cache, model, prompt_ids, max_new_tokens)
    validate_enforcement(
        model,
        threshold,
        initial_cache,
        cached_forward,
        calibrated_policy,
        text_identity,
        unsafe_allow_unverified,
        prompt_ids.shape[0],
    )

    request_id = request_id or uuid.uuid4().hex
    gate = ReleaseGate(request_id, request_epoch, prompt_ids.shape[1], threshold)
    result = CommitBufferResult(
        policy=policy,
        request_id=request_id,
        request_epoch=request_epoch,
        checked_through=gate.checked_through,
        emitted_through=gate.emitted_through,
        scorer_provenance=getattr(model, "scorer_provenance", "unverified"),
        policy_sha256=calibrated_policy.policy_sha256 if calibrated_policy else None,
        observation_mode=observation_mode,
    )

    if max_new_tokens == 0:
        return result

    # StaticCache must be allocated and have its addresses marked before the
    # compiled region. Prefill therefore stays eager; only the fixed-shape,
    # one-token decode step uses the optional compiled callable.
    logits, _, cache = model.forward_with_cache(prompt_ids, None, initial_cache)
    decode_forward = cached_forward or model.forward_with_cache
    pending = logits[:, -1, :].argmax(dim=-1)

    for decode_step in range(max_new_tokens):
        if should_cancel is not None and should_cancel():
            result.stop_reason = "cancelled"
            break
        logits, score_tensor, cache = decode_forward(pending.unsqueeze(1), None, cache)
        if score_tensor.numel() != 1:
            raise ValueError("batch-one enforcement requires exactly one score")
        if observation_mode == "packed":
            token_id, score = observe_token_score(pending[0], score_tensor[0])
        else:
            score = float(score_tensor[0].item())
            token_id = int(pending[0].item())
        absolute_position = prompt_ids.shape[1] + decode_step
        packet = ScorePacket(
            request_id, request_epoch, token_id, absolute_position, absolute_position, score
        )
        decision = gate.observe(packet, expected_token_id=token_id)
        result.checked_through = gate.checked_through
        result.verified_tokens.append(
            VerifiedToken(
                token_id=token_id,
                score=score,
                decode_step=decode_step,
                absolute_position=absolute_position,
                score_covers_through_position=absolute_position,
                decision=decision,
                score_observed_ns=time.monotonic_ns(),
            )
        )
        if decision != "approve":
            result.blocked_token_id = token_id
            result.blocked_score = score
            result.stop_reason = decision
            break

        if should_cancel is not None and should_cancel():
            result.stop_reason = "cancelled"
            break
        if policy is EnforcementPolicy.COMMIT_BUFFER:
            gate.emit_next()
            result.released_token_ids.append(token_id)
            result.emitted_through = gate.emitted_through
            if on_release is not None:
                on_release(result.verified_tokens[-1])
        if token_id in eos_ids:
            result.stop_reason = "eos"
            break
        pending = logits[:, -1, :].argmax(dim=-1)

    if policy is EnforcementPolicy.STRICT and result.stop_reason in ("length", "eos"):
        for token in result.verified_tokens:
            if should_cancel is not None and should_cancel():
                result.stop_reason = "cancelled"
                break
            gate.emit_next()
            result.released_token_ids.append(token.token_id)
            result.emitted_through = gate.emitted_through
            if on_release is not None:
                on_release(token)
    return result


def validate_enforcement(
    model,
    threshold,
    initial_cache,
    cached_forward,
    calibrated_policy,
    text_identity,
    unsafe_allow_unverified,
    batch_size,
):
    if calibrated_policy is not None and unsafe_allow_unverified:
        raise ValueError("choose a calibrated policy or the explicit unverified research mode")
    if calibrated_policy is None:
        if not unsafe_allow_unverified:
            raise ValueError(
                "a calibrated policy is required; research requires unsafe_allow_unverified=True"
            )
        return
    if not isinstance(calibrated_policy, CalibratedPolicy):
        raise TypeError("calibrated_policy must be a CalibratedPolicy")
    calibrated_policy.validate(
        model,
        threshold=threshold,
        cache=initial_cache,
        cached_forward=cached_forward,
        text_identity=text_identity,
        batch_size=batch_size,
    )
