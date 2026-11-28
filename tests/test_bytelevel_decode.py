"""Compare the opt-in ASCII cache with the reference sink token by token."""

import random
from types import SimpleNamespace

import pytest
from tokenizers.decoders import ByteLevel

from torch_compile_guardrails.serve import ApprovedTextSink
from torch_compile_guardrails.serve.bytelevel_decode import IncrementalByteLevelTokenizer


class ByteTokenizer:
    is_fast = True
    backend_tokenizer = SimpleNamespace(decoder=ByteLevel())

    def get_added_vocab(self):
        return {"<special>": 256}

    def decode(self, ids, **kwargs):
        assert kwargs == {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        return bytes(value for value in ids if value != 256).decode("utf-8", errors="replace")


def compare(ids, stops):
    base_text, cached_text = [], []
    tokenizer = ByteTokenizer()
    cached = IncrementalByteLevelTokenizer(tokenizer)
    reference = ApprovedTextSink(tokenizer, base_text.append, stops)
    candidate = ApprovedTextSink(cached, cached_text.append, stops)
    for token in ids:
        a, b = reference.push(token), candidate.push(token)
        assert a == b and base_text == cached_text
        if a:
            break
    reference.finish(complete=True)
    candidate.finish(complete=True)
    assert base_text == cached_text and reference.emitted == candidate.emitted
    return cached


def test_ascii_stop_string_across_tokens_and_unicode_fallback():
    assert not compare(list(b"hello STOP ignored"), ["STOP"]).used_fallback
    assert compare(list("hello € and STOP".encode()), ["STOP"]).used_fallback
    assert compare(list("hello 🎯 tail".encode()), ["🎯"]).used_fallback
    assert compare([65, 256, 66], []).used_fallback


def test_incomplete_and_invalid_bytes_match_reference():
    for ids in ([65, 0xE2], [65, 0xE2, 0x82, 0xAC, 66], [65, 0xFF, 66], [0xF0, 0x9F, 0x8E]):
        compare(ids, ["AB"])


@pytest.mark.parametrize("seed", range(50))
def test_seeded_byte_sequences_match_every_release(seed):
    rng = random.Random(seed)
    ids = [rng.randrange(257) for _ in range(rng.randrange(1, 80))]
    compare(ids, ["AB", "STOP"])


def test_rejects_non_bytelevel_and_mutated_prefix():
    with pytest.raises(ValueError, match="ByteLevel"):
        IncrementalByteLevelTokenizer(SimpleNamespace(is_fast=False))
    cached = IncrementalByteLevelTokenizer(ByteTokenizer())
    cached.decode([65], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    with pytest.raises(ValueError, match="prefix"):
        cached.decode([66], skip_special_tokens=True, clean_up_tokenization_spaces=False)
