import pytest

from torch_compile_guardrails.serve.gate import ScorePacket
from torch_compile_guardrails.serve.score_coordinator import ScoreCoordinator


def packet(request, epoch, position, token, score, covered=None):
    return ScorePacket(
        request, epoch, token, position, position if covered is None else covered, score
    )


def test_scores_follow_request_identity_across_batch_reordering():
    gate = ScoreCoordinator()
    gate.open("a", 0, 3, 0.5)
    gate.open("b", 0, 8, 0.5)
    gate.submit("a", 0, 3, 31)
    gate.submit("b", 0, 8, 81)
    assert gate.observe(packet("b", 0, 8, 81, 0.1)) == ("approve", 81)
    assert gate.observe(packet("a", 0, 3, 31, 0.9)) == ("block", None)
    assert gate.close("a", 0) == 0
    assert gate.close("b", 0) == 0


def test_prompt_score_cannot_release_sampled_token_and_tail_is_discarded():
    gate = ScoreCoordinator()
    gate.open("x", 2, 4, 0.5)
    gate.submit("x", 2, 4, 10)
    with pytest.raises(ValueError):
        gate.observe(packet("x", 2, 4, 10, 0.1, covered=3))
    assert gate.close("x", 2) == 1


def test_fifo_and_token_identity_are_required():
    gate = ScoreCoordinator(max_pending=2)
    gate.open("x", 0, 2, 0.5)
    gate.submit("x", 0, 2, 12)
    gate.submit("x", 0, 3, 13)
    with pytest.raises(ValueError):
        gate.submit("x", 0, 4, 14)
    with pytest.raises(ValueError):
        gate.observe(packet("x", 0, 3, 13, 0.1))
    with pytest.raises(ValueError):
        gate.observe(packet("x", 0, 2, 99, 0.1))
    assert gate.observe(packet("x", 0, 2, 12, 0.1)) == ("approve", 12)
    assert gate.observe(packet("x", 0, 3, 13, 0.1)) == ("approve", 13)


def test_cancellation_and_epoch_reuse_reject_late_scores():
    gate = ScoreCoordinator()
    gate.open("x", 0, 1, 0.5)
    gate.submit("x", 0, 1, 1)
    assert gate.close("x", 0) == 1
    with pytest.raises(ValueError):
        gate.open("x", 0, 1, 0.5)
    gate.open("x", 1, 1, 0.5)
    gate.submit("x", 1, 1, 2)
    with pytest.raises(ValueError):
        gate.observe(packet("x", 0, 1, 1, 0.1))
    assert gate.observe(packet("x", 1, 1, 2, 0.1)) == ("approve", 2)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_score_terminates_request_without_release(score):
    gate = ScoreCoordinator()
    gate.open("x", 0, 0, 0.5)
    gate.submit("x", 0, 0, 8)
    assert gate.observe(packet("x", 0, 0, 8, score)) == ("invalid", None)
    with pytest.raises(ValueError):
        gate.submit("x", 0, 1, 9)


def test_block_discards_later_pending_candidates():
    gate = ScoreCoordinator()
    gate.open("x", 0, 0, 0.5)
    gate.submit("x", 0, 0, 1)
    gate.submit("x", 0, 1, 2)
    assert gate.observe(packet("x", 0, 0, 1, 0.7)) == ("block", None)
    assert gate.close("x", 0) == 1
