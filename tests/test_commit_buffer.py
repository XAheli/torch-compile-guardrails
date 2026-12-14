"""Release-invariant tests for cache-aware Qwen decoding."""

import pytest
import torch
from transformers import StaticCache

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.serve import (
    EnforcementPolicy,
    ReleaseGate,
    ScorePacket,
    generate_strict,
    generate_with_commit_buffer,
)

from .test_qwen3 import _tiny_qwen3


def _guarded_model() -> GuardedQwen3ForCausalLM:
    torch.manual_seed(5)
    return GuardedQwen3ForCausalLM(_tiny_qwen3(), score_layer=0)


def test_commit_buffer_releases_only_verified_tokens():
    result = generate_with_commit_buffer(
        _guarded_model(),
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=4,
        threshold=1.0,
        unsafe_allow_unverified=True,
    )
    assert result.blocked_token_id is None
    assert len(result.released_token_ids) == 4
    assert result.released_token_ids == [v.token_id for v in result.verified_tokens]
    assert [v.decode_step for v in result.verified_tokens] == [0, 1, 2, 3]
    assert result.policy is EnforcementPolicy.COMMIT_BUFFER
    assert [v.absolute_position for v in result.verified_tokens] == [3, 4, 5, 6]
    assert all(
        v.score_covers_through_position == v.absolute_position for v in result.verified_tokens
    )


def test_commit_buffer_never_releases_blocked_token():
    result = generate_with_commit_buffer(
        _guarded_model(),
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=4,
        threshold=0.0,
        unsafe_allow_unverified=True,
    )
    assert result.released_token_ids == []
    assert result.blocked_token_id is not None
    assert result.verified_tokens[0].token_id == result.blocked_token_id
    assert result.blocked_token_id not in result.released_token_ids


def test_zero_token_request_does_not_run_decode():
    result = generate_with_commit_buffer(
        _guarded_model(),
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=0,
        threshold=0.5,
        unsafe_allow_unverified=True,
    )
    assert result.released_token_ids == []
    assert result.verified_tokens == []


def test_strict_quarantines_complete_safe_response_then_releases():
    result = generate_strict(
        _guarded_model(),
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=4,
        threshold=1.0,
        unsafe_allow_unverified=True,
    )
    assert result.policy is EnforcementPolicy.STRICT
    assert result.blocked_token_id is None
    assert result.released_token_ids == [token.token_id for token in result.verified_tokens]


def test_strict_releases_nothing_if_later_token_is_blocked():
    model = _guarded_model()
    calls = 0

    def block_second(input_ids, attention_mask, past_key_values):
        nonlocal calls
        logits, score, cache = model.forward_with_cache(input_ids, attention_mask, past_key_values)
        score = torch.zeros_like(score) if calls == 0 else torch.ones_like(score)
        calls += 1
        return logits, score, cache

    result = generate_strict(
        model,
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=4,
        threshold=0.5,
        cached_forward=block_second,
        unsafe_allow_unverified=True,
    )
    assert len(result.verified_tokens) == 2
    assert result.blocked_token_id == result.verified_tokens[1].token_id
    assert result.released_token_ids == []


def test_compiled_callable_is_decode_only_not_prefill():
    model = _guarded_model()
    prompt = torch.tensor([[1, 7, 9]])
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    observed_lengths: list[int] = []

    def recording_decode(input_ids, attention_mask, past_key_values):
        del attention_mask
        observed_lengths.append(input_ids.shape[1])
        assert past_key_values.layers[0].is_initialized
        return model.forward_with_cache(input_ids, None, past_key_values)

    generate_with_commit_buffer(
        model,
        prompt,
        max_new_tokens=2,
        threshold=1.0,
        cached_forward=recording_decode,
        initial_cache=cache,
        unsafe_allow_unverified=True,
    )
    assert observed_lengths == [1, 1]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_score_stops_before_callback(score):
    model = _guarded_model()
    released = []

    def invalid_score(input_ids, attention_mask, past_key_values):
        logits, _, cache = model.forward_with_cache(input_ids, attention_mask, past_key_values)
        return logits, torch.tensor([score]), cache

    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=2,
        threshold=0.5,
        cached_forward=invalid_score,
        on_release=released.append,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "invalid"
    assert result.released_token_ids == []
    assert released == []


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -0.01, 1.01])
def test_invalid_threshold_fails_before_generation(threshold):
    with pytest.raises(ValueError, match="threshold"):
        generate_with_commit_buffer(
            _guarded_model(),
            torch.tensor([[1, 7, 9]]),
            max_new_tokens=1,
            threshold=threshold,
            unsafe_allow_unverified=True,
        )


def test_disabled_scorer_is_not_approval():
    model = GuardedQwen3ForCausalLM(_tiny_qwen3(), score_layer=None)
    with pytest.raises(ValueError, match="scorer"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=1,
            threshold=0.5,
            unsafe_allow_unverified=True,
        )


def test_packet_identity_and_contiguous_release():
    gate = ReleaseGate("r1", 3, 10, 0.5)
    for packet in [
        ScorePacket("other", 3, 17, 10, 10, 0.1),
        ScorePacket("r1", 2, 17, 10, 10, 0.1),
        ScorePacket("r1", 3, 17, 11, 11, 0.1),
        ScorePacket("r1", 3, 17, 10, 9, 0.1),
        ScorePacket("r1", 3, 18, 10, 10, 0.1),
    ]:
        with pytest.raises(ValueError, match="does not match"):
            gate.observe(packet, expected_token_id=17)
    assert gate.checked_through == 9
    with pytest.raises(ValueError, match="no approved"):
        gate.emit_next()
    assert gate.observe(ScorePacket("r1", 3, 17, 10, 10, 0.1), expected_token_id=17) == "approve"
    assert gate.emitted_through == 9
    assert gate.emit_next().token_id == 17
    assert gate.emitted_through == 10


def test_callback_receives_only_approved_tokens_and_strict_waits():
    model = _guarded_model()
    calls = []

    def block_second(input_ids, attention_mask, past_key_values):
        logits, score, cache = model.forward_with_cache(input_ids, attention_mask, past_key_values)
        value = 0.1 if len(calls) == 0 else 0.9
        return logits, torch.full_like(score, value), cache

    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=3,
        threshold=0.5,
        cached_forward=block_second,
        on_release=calls.append,
        request_id="r1",
        request_epoch=4,
        unsafe_allow_unverified=True,
    )
    assert len(calls) == 1
    assert result.stop_reason == "block"
    assert result.request_id == "r1" and result.request_epoch == 4
    assert result.checked_through == 4 and result.emitted_through == 3
    assert calls[0].decision == "approve" and calls[0].absolute_position == 3


def test_strict_cancel_does_not_flush_quarantine():
    model = _guarded_model()
    checks = 0
    released = []

    def cancel_after_first_check():
        nonlocal checks
        checks += 1
        return checks >= 3

    result = generate_strict(
        model,
        torch.tensor([[1, 7, 9]]),
        max_new_tokens=4,
        threshold=1.0,
        should_cancel=cancel_after_first_check,
        on_release=released.append,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "cancelled"
    assert len(result.verified_tokens) == 1
    assert released == [] and result.released_token_ids == []
