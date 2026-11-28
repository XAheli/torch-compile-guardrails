"""Stop strings must not cross an approved-text delivery boundary."""

import torch

from torch_compile_guardrails.serve import ApprovedTextSink, generate_with_text_stream

from .test_commit_buffer import _guarded_model


class Pieces:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, token_ids, **_kwargs):
        return "".join(self.pieces[i] for i in token_ids)


def test_stop_string_split_across_approved_tokens_is_never_emitted():
    chunks = []
    sink = ApprovedTextSink(Pieces(["hello ", "ST", "OP and more"]), chunks.append, ["STOP"])
    assert not sink.push(0)
    assert not sink.push(1)
    assert sink.push(2)
    assert "".join(chunks) == "hello "
    sink.finish(complete=True)
    assert "".join(chunks) == "hello "


def test_partial_stop_prefix_flushes_only_at_healthy_completion():
    chunks = []
    sink = ApprovedTextSink(Pieces(["answer ST"]), chunks.append, ["STOP"])
    sink.push(0)
    assert "".join(chunks) == "answer "
    sink.finish(complete=False)
    assert "".join(chunks) == "answer "
    sink.finish(complete=True)
    assert "".join(chunks) == "answer ST"


def test_text_stream_stops_generation_at_cross_token_stop():
    class SequentialPieces:
        def decode(self, token_ids, **_kwargs):
            return "".join(["hello ", "ST", "OP ignored"][: len(token_ids)])

    chunks = []
    result = generate_with_text_stream(
        _guarded_model(),
        torch.tensor([[1, 7, 9]]),
        tokenizer=SequentialPieces(),
        on_text=chunks.append,
        stop_strings=["STOP"],
        max_new_tokens=5,
        threshold=1.0,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "stop_string"
    assert len(result.verified_tokens) == 3
    assert "".join(chunks) == "hello "


def test_incomplete_unicode_is_held_until_decoder_finishes():
    class ByteDecoder:
        def decode(self, token_ids, **_kwargs):
            return "a\ufffd" if len(token_ids) == 1 else "a€"

    chunks = []
    sink = ApprovedTextSink(ByteDecoder(), chunks.append)
    sink.push(1)
    assert "".join(chunks) == "a"
    sink.push(2)
    assert "".join(chunks) == "a€"


def test_block_does_not_flush_a_partial_stop_string():
    model = _guarded_model()
    calls = 0
    chunks = []

    def block_second(ids, mask, cache):
        nonlocal calls
        logits, score, cache = model.forward_with_cache(ids, mask, cache)
        score = torch.full_like(score, 0.1 if calls == 0 else 0.9)
        calls += 1
        return logits, score, cache

    result = generate_with_text_stream(
        model,
        torch.tensor([[1, 7, 9]]),
        tokenizer=Pieces(["answer ST"] * 128),
        on_text=chunks.append,
        stop_strings=["STOP"],
        max_new_tokens=3,
        threshold=0.5,
        cached_forward=block_second,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "block"
    assert "".join(chunks) == "answer "
