"""A fixed batch must not release a rejected or another request's token."""

import pytest
import torch

from torch_compile_guardrails.serve import generate_fixed_batch

from .test_commit_buffer import _guarded_model


def test_fixed_batch_tracks_independent_block_positions_and_callbacks():
    model = _guarded_model()
    calls = 0
    released = []

    def marker(ids, mask, cache):
        nonlocal calls
        logits, scores, cache = model.forward_with_cache(ids, mask, cache)
        values = [
            [0.9, 0.1, 0.1, 0.1],
            [0.1, 0.9, 0.1, 0.1],
            [0.1, 0.1, 0.1, float("nan")],
            [0.1, 0.1, 0.1, 0.1],
        ]
        scores = torch.tensor(values[calls], dtype=scores.dtype, device=scores.device)
        calls += 1
        return logits, scores, cache

    results = generate_fixed_batch(
        model,
        torch.tensor([[1, 7, 9], [1, 8, 9], [1, 6, 9], [1, 5, 9]]),
        request_ids=["a", "b", "c", "d"],
        request_epochs=[3, 4, 5, 6],
        max_new_tokens=4,
        threshold=0.5,
        cached_forward=marker,
        on_release=lambda request, epoch, token: released.append((request, epoch, token)),
        unsafe_allow_unverified=True,
    )
    assert [r.stop_reason for r in results] == ["block", "block", "length", "invalid"]
    assert [len(r.released_token_ids) for r in results] == [0, 1, 4, 2]
    assert [(r.checked_through, r.emitted_through) for r in results] == [
        (3, 2),
        (4, 3),
        (6, 6),
        (5, 4),
    ]
    assert [(name, epoch) for name, epoch, _ in released].count(("b", 4)) == 1
    for name, epoch, token in released:
        result = results[["a", "b", "c", "d"].index(name)]
        assert epoch == result.request_epoch and token.decision == "approve"
        assert token.score_covers_through_position == token.absolute_position


def test_fixed_batch_rejects_duplicate_request_ids():
    with pytest.raises(ValueError, match="unique"):
        generate_fixed_batch(
            _guarded_model(),
            torch.tensor([[1], [2]]),
            request_ids=["x", "x"],
            max_new_tokens=1,
            threshold=0.5,
            unsafe_allow_unverified=True,
        )


def test_fixed_batch_cancellation_does_not_affect_other_request():
    released = []
    results = generate_fixed_batch(
        _guarded_model(),
        torch.tensor([[1, 7, 9], [1, 8, 9]]),
        request_ids=["cancel", "active"],
        max_new_tokens=2,
        threshold=1.0,
        should_cancel=lambda request_id: request_id == "cancel",
        on_release=lambda request_id, _epoch, _token: released.append(request_id),
        unsafe_allow_unverified=True,
    )
    assert results[0].stop_reason == "cancelled" and results[0].released_token_ids == []
    assert results[1].stop_reason == "length" and len(results[1].released_token_ids) == 2
    assert released == ["active", "active"]
