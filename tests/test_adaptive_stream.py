import random

import pytest

from torch_compile_guardrails.serve.adaptive_stream import PolicyDelayedScoreStream


class Pieces:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


def make(policy, pieces=None, length=5):
    chunks = []
    stream = PolicyDelayedScoreStream(
        Pieces(pieces or ["A", "B", "C", "D", "E", "!"]),
        chunks.append,
        policy=policy,
        request_id="r",
        epoch=0,
        threshold=0.5,
        max_tokens=length,
    )
    return stream, chunks


def test_adaptive_uses_current_score_and_does_not_flush_on_block():
    stream, chunks = make("adaptive")
    assert stream.feed([0, 1], [0.41]) == "open"
    assert chunks == []
    assert stream.feed([0, 1, 2], [0.41, 0.2]) == "open"
    assert "".join(chunks) == "AB"
    assert stream.feed([0, 1, 2, 3], [0.41, 0.2, 0.42]) == "open"
    assert stream.feed([0, 1, 2, 3, 4], [0.41, 0.2, 0.42, 0.7]) == "block"
    assert "".join(chunks) == "AB"
    assert stream.discarded_approved == 1


def test_sentence_policy_flushes_on_boundary_and_healthy_end():
    stream, chunks = make("sentence", ["Hello", ".", " Next", "!", " End", "X"])
    assert stream.feed([0, 1], [0.1]) == "open"
    assert chunks == []
    assert stream.feed([0, 1, 2], [0.1, 0.1]) == "open"
    assert "".join(chunks) == "Hello."
    assert stream.feed([0, 1, 2, 3, 4, 5], [0.1] * 5) == "length"
    assert "".join(chunks) == "Hello. Next! End"


@pytest.mark.parametrize("policy", ["fixed-1", "fixed-16", "fixed-64", "adaptive", "sentence"])
def test_chunking_does_not_change_release(policy):
    pieces = ["A", "B.", "C", "D!", "E", "X"]
    scores = [0.1, 0.42, 0.2, 0.41, 0.49]
    all_tokens = [0, 1, 2, 3, 4, 5]
    whole, left = make(policy, pieces)
    stepped, right = make(policy, pieces)
    assert whole.feed(all_tokens, scores, engine_finished=True) == "length"
    for n in range(1, 7):
        stepped.feed(all_tokens[:n], scores[: max(0, n - 1)], engine_finished=n == 6)
    assert whole.released == stepped.released
    assert left == right


@pytest.mark.parametrize("terminal", ["cancel", "timeout", "finish_incomplete"])
def test_terminal_paths_discard_held_approved_tokens(terminal):
    stream, chunks = make("adaptive")
    stream.feed([0, 1], [0.41])
    getattr(stream, terminal)()
    assert chunks == []
    assert stream.discarded_approved == 1


def test_invalid_score_does_not_flush_held_tokens():
    stream, chunks = make("adaptive")
    stream.feed([0, 1], [0.41])
    assert stream.feed([0, 1, 2], [0.41, float("nan")]) == "invalid"
    assert chunks == []
    assert stream.discarded_approved == 1


def test_score_and_token_rewrite_is_terminal():
    stream, chunks = make("adaptive")
    stream.feed([0, 1], [0.41])
    with pytest.raises(ValueError):
        stream.feed([0, 2, 3], [0.41, 0.1])
    assert stream.status == "error"
    assert chunks == []


def test_random_batch_boundaries_match_per_score_feeds():
    rng = random.Random(20261123)
    for _ in range(100):
        policy = rng.choice(["fixed-1", "fixed-16", "fixed-64", "adaptive", "sentence"])
        scores = [rng.random() for _ in range(5)]
        tokens = [0, 1, 2, 3, 4, 5]
        one, a = make(policy)
        split, b = make(policy)
        one.feed(tokens, scores, engine_finished=True)
        n = 0
        while split.status == "open" and n < len(tokens):
            n = min(len(tokens), n + rng.randint(1, 3))
            split.feed(tokens[:n], scores[: max(0, n - 1)], engine_finished=n == len(tokens))
        assert one.status == split.status
        assert one.released == split.released
        assert a == b
