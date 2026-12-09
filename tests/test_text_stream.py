"""Stop strings must not cross an approved-text delivery boundary."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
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


class ByteLevelPieces:
    is_fast = True
    backend_tokenizer = SimpleNamespace(decoder=type("ByteLevel", (), {})())
    all_special_ids = [99]
    pieces = {
        0: "a",
        1: "ï¿½",
        2: "b",
        3: "â",
        4: "Ĥ¬",
        5: "<added>",
        6: "Ģ",
        7: "Ĳ",
        8: "ł",
        9: "°",
        10: "í",
        11: "¾",
        99: "<skip>",
    }
    raw = {
        0: b"a",
        1: b"\xef\xbf\xbd",
        2: b"b",
        3: b"\xe2",
        4: b"\x82\xac",
        5: b"<added>",
        6: b"\x80",
        7: b"\x90",
        8: b"\xa0",
        9: b"\xb0",
        10: b"\xed",
        11: b"\xbe",
    }

    def get_added_vocab(self):
        return {"<added>": 5, "<skip>": 99}

    def convert_ids_to_tokens(self, token_ids):
        return [self.pieces[token] for token in token_ids]

    def convert_tokens_to_ids(self, pieces):
        inverse = {piece: token for token, piece in self.pieces.items()}
        return [inverse.get(piece) for piece in pieces]

    def decode(self, token_ids, **_kwargs):
        return b"".join(self.raw[token] for token in token_ids if token != 99).decode(
            "utf8", errors="replace"
        )


def test_bytelevel_preserves_literal_replacement_and_holds_incomplete_bytes():
    chunks = []
    sink = ApprovedTextSink(ByteLevelPieces(), chunks.append)
    for token in (0, 1, 2, 99, 5, 3):
        assert not sink.push(token)
    assert "".join(chunks) == "a\ufffdb<added>"
    sink.finish(complete=True)
    assert "".join(chunks) == "a\ufffdb<added>"
    assert not sink.push(4)
    assert "".join(chunks) == "a\ufffdb<added>€"


def test_literal_replacement_can_be_a_stop_string():
    chunks = []
    sink = ApprovedTextSink(ByteLevelPieces(), chunks.append, ["\ufffd"])
    assert not sink.push(0)
    assert sink.push(1)
    assert "".join(chunks) == "a"


def test_invalid_utf8_prefix_emits_stable_replacements():
    chunks = []
    sink = ApprovedTextSink(ByteLevelPieces(), chunks.append)
    assert not sink.push(0)
    assert not sink.push(10)
    assert "".join(chunks) == "a"
    assert not sink.push(11)
    assert "".join(chunks) == "a\ufffd\ufffd"
    assert not sink.push(6)
    assert "".join(chunks) == "a\ufffd\ufffd\ufffd"


def test_bytelevel_mismatch_falls_back_to_conservative_holdback():
    class MismatchedByteLevel(ByteLevelPieces):
        def decode(self, token_ids, **kwargs):
            return super().decode(token_ids, **kwargs).replace("a", "X")

    chunks = []
    sink = ApprovedTextSink(MismatchedByteLevel(), chunks.append)
    for token in (0, 1, 2):
        assert not sink.push(token)
    sink.finish(complete=True)
    assert "".join(chunks) == "X"


def test_stream_audit_oracle_distinguishes_literal_and_incomplete_replacement():
    pytest.importorskip("aiohttp")
    script = Path(__file__).resolve().parents[1] / "scripts/audit_vllm_stream.py"
    expected = runpy.run_path(str(script))["expected_stable_text"]
    tokenizer = ByteLevelPieces()
    assert expected(tokenizer, [0, 1, 2]) == "a\ufffdb"
    assert expected(tokenizer, [0, 3]) == "a"
    assert expected(tokenizer, [0, 3, 4]) == "a€"
    assert expected(tokenizer, [0, 99, 5, 1]) == "a<added>\ufffd"
    assert expected(tokenizer, [0, 10, 11]) == "a\ufffd\ufffd"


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
