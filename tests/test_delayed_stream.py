import random

import pytest

from torch_compile_guardrails.serve.delayed_stream import DelayedScoreStream


class Pieces:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **_):
        return "".join(self.pieces[i] for i in ids)


def session(pieces=None, **kwargs):
    chunks = []
    stream = DelayedScoreStream(
        Pieces(pieces or ["A", "B", "C", "D"]),
        chunks.append,
        request_id="r",
        epoch=0,
        threshold=0.5,
        max_tokens=kwargs.pop("max_tokens", 3),
        **kwargs,
    )
    return stream, chunks


def test_final_candidate_is_checked_using_extra_unreleased_sample():
    stream, chunks = session()
    assert stream.feed([0], []) == "open"
    assert chunks == []
    assert stream.feed([0, 1], [0.1]) == "open"
    assert stream.feed([0, 1, 2], [0.1, 0.2]) == "open"
    assert stream.feed([0, 1, 2, 3], [0.1, 0.2, 0.3], engine_finished=True) == "length"
    assert stream.released == [0, 1, 2]
    assert "".join(chunks) == "ABC"
    assert stream.discarded_unscored == 0
    with pytest.raises(ValueError):
        stream.feed([0, 1, 2, 3], [0.1, 0.2, 0.3])


def test_final_block_does_not_release_final_or_lookahead_token():
    stream, chunks = session()
    assert stream.feed([0, 1, 2, 3], [0.1, 0.2, 0.9]) == "block"
    assert stream.released == [0, 1]
    assert "".join(chunks) == "AB"


def test_eos_and_stop_strings_stop_before_lookahead():
    stream, chunks = session(["hello ", "ST", "OP hidden", "extra"], stop_strings=["STOP"])
    assert stream.feed([0, 1, 2, 3], [0.1, 0.2, 0.3]) == "stop_string"
    assert "".join(chunks) == "hello "
    stream, chunks = session(["hello", "", "late", "extra"], eos_token_ids=[1])
    assert stream.feed([0, 1, 2], [0.1, 0.1]) == "eos"
    assert "".join(chunks) == "hello"
    assert stream.released == [0, 1]
    assert stream.discarded_unscored == 1


def test_unscored_tail_and_timeout_never_flush_partial_stop_prefix():
    stream, chunks = session(["hello ST", "OP", "late", "extra"], stop_strings=["STOP"])
    assert stream.feed([0, 1], [0.1], engine_finished=True) == "unscored_tail"
    assert "".join(chunks) == "hello "
    stream, chunks = session(["hello ST", "OP", "late", "extra"], stop_strings=["STOP"])
    stream.feed([0, 1], [0.1])
    stream.timeout()
    assert stream.status == "timeout"
    assert "".join(chunks) == "hello "
    with pytest.raises(ValueError):
        stream.feed([0, 1, 2], [0.1, 0.1])


@pytest.mark.parametrize("tokens,scores", [([1, 0], [0.1]), ([0, 1], [0.2]), ([0], [0.1])])
def test_nonmonotone_or_uncovered_output_is_terminal(tokens, scores):
    stream, chunks = session()
    stream.feed([0, 1], [0.1])
    with pytest.raises(ValueError):
        stream.feed(tokens, scores)
    assert stream.status == "error"
    assert "".join(chunks) == "A"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_scores_end_stream(bad):
    stream, chunks = session()
    assert stream.feed([0, 1], [bad]) == "invalid"
    assert chunks == []


def test_cancellation_is_per_request():
    left, left_chunks = session()
    right, right_chunks = session()
    left.feed([0], [])
    right.feed([0], [])
    left.cancel()
    assert left.status == "cancelled"
    assert right.feed([0, 1], [0.1]) == "open"
    assert left_chunks == []
    assert right_chunks == ["A"]


def test_buffer_holds_approved_tokens_until_chunk_and_discards_them_on_block():
    stream, chunks = session(max_tokens=3, release_buffer_tokens=2)
    assert stream.feed([0, 1], [0.1]) == "open"
    assert chunks == []
    assert stream.feed([0, 1, 2], [0.1, 0.1]) == "open"
    assert "".join(chunks) == "AB"
    assert stream.feed([0, 1, 2, 3], [0.1, 0.1, 0.9]) == "block"
    assert stream.released == [0, 1]
    stream, chunks = session(max_tokens=3, release_buffer_tokens=4)
    assert stream.feed([0, 1, 2], [0.1, 0.9]) == "block"
    assert stream.discarded_approved == 1
    assert chunks == []


def test_buffer_flushes_only_on_healthy_finish():
    stream, chunks = session(max_tokens=3, release_buffer_tokens=4)
    assert stream.feed([0, 1, 2, 3], [0.1, 0.2, 0.3]) == "length"
    assert "".join(chunks) == "ABC"
    stream, chunks = session(max_tokens=3, release_buffer_tokens=4)
    stream.feed([0, 1], [0.1])
    stream.timeout()
    assert stream.discarded_approved == 1
    assert chunks == []


def test_incomplete_engine_stream_discards_approved_buffer():
    stream, chunks = session(max_tokens=3, release_buffer_tokens=4)
    stream.feed([0, 1], [0.1])
    stream.finish_incomplete()
    assert stream.status == "unscored_tail"
    assert stream.discarded_approved == 1
    assert chunks == []


def test_interleaved_requests_preserve_scored_prefix_with_random_chunking():
    rng = random.Random(20261123)
    all_streams = []
    for index in range(100):
        length = rng.randint(1, 30)
        width = rng.choice([1, 4, 16])
        tokens = [rng.randrange(4) for _ in range(length)]
        scores = [rng.random() for _ in range(length)]
        chunks = []
        stream = DelayedScoreStream(
            Pieces(["A", "B", "C", "D"]),
            chunks.append,
            request_id=f"request-{index}",
            epoch=index,
            threshold=0.8,
            max_tokens=length,
            release_buffer_tokens=width,
        )
        all_streams.append(
            {
                "stream": stream,
                "tokens": tokens,
                "scores": scores,
                "chunks": chunks,
                "length": length,
                "width": width,
                "seen": 0,
            }
        )
    active = list(all_streams)
    while active:
        case = rng.choice(active)
        case["seen"] = min(case["length"] + 1, case["seen"] + rng.randint(1, 5))
        seen = case["seen"]
        tokens = (case["tokens"] + [0])[:seen]
        scores = case["scores"][: max(0, seen - 1)]
        case["stream"].feed(tokens, scores, engine_finished=seen == case["length"] + 1)
        if case["stream"].status != "open":
            active.remove(case)
    for case in all_streams:
        first_block = next((i for i, score in enumerate(case["scores"]) if score >= 0.8), None)
        approved = case["length"] if first_block is None else first_block
        released = approved if first_block is None else approved // case["width"] * case["width"]
        assert case["stream"].released == case["tokens"][:released]
        assert "".join(case["chunks"]) == "".join("ABCD"[i] for i in case["tokens"][:released])
        assert case["stream"].status == ("length" if first_block is None else "block")
