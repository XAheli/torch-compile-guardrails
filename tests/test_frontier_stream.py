import pytest

from torch_compile_guardrails.serve.frontier_stream import ThreeLevelDelayedScoreStream


class Tokens:
    def decode(self, ids, **kwargs):
        return "".join(chr(65 + i) for i in ids)


def make():
    pieces = []
    stream = ThreeLevelDelayedScoreStream(
        Tokens(), pieces.append, request_id="x", epoch=0, threshold=0.5, max_tokens=4
    )
    return stream, pieces


@pytest.mark.parametrize("score,width", [(0.249, 1), (0.25, 16), (0.399, 16), (0.4, 64)])
def test_level_boundaries(score, width):
    stream, _ = make()
    assert stream._width([0, 1], 0, score) == width


def test_block_does_not_emit_pending_text():
    stream, pieces = make()
    assert stream.feed([0, 1], [0.3]) == "open"
    assert not pieces
    assert stream.feed([0, 1, 2], [0.3, 0.5]) == "block"
    assert not pieces


def test_chunked_and_batched_feeds_agree():
    a, x = make()
    b, y = make()
    ids = [0, 1, 2, 3, 4]
    scores = [0.1, 0.3, 0.2, 0.4]
    assert a.feed(ids, scores, engine_finished=True) == "length"
    for n in range(1, len(ids) + 1):
        b.feed(ids[:n], scores[: max(0, n - 1)], engine_finished=n == len(ids))
    assert a.released == b.released
    assert x == y
