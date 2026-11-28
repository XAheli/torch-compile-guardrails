import pytest

from torch_compile_guardrails.experiments.span_replay import (
    offsets_to_intervals,
    replay,
    validate_intervals,
)


class CharacterTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


def make(text, scores, spans, **kwargs):
    return replay(
        tokenizer=CharacterTokenizer(),
        response=text,
        token_ids=[ord(c) for c in text],
        scores=scores,
        intervals=spans,
        threshold=0.5,
        **kwargs,
    )


def test_offsets_are_unicode_code_points_and_half_open():
    text = "a🧪中z"
    assert offsets_to_intervals([1, 2], text) == [(1, 3)]
    assert offsets_to_intervals([0, 2], text) == [(0, 1), (2, 3)]
    assert validate_intervals([(1, 3)], text) == [(1, 3)]
    with pytest.raises(ValueError):
        offsets_to_intervals([4], text)
    with pytest.raises(ValueError):
        offsets_to_intervals([1, 1], text)
    with pytest.raises(ValueError):
        validate_intervals([(0, 2), (1, 3)], text)


def test_delivery_intersects_all_spans_and_counts_misses():
    result = make("abcdef", [0.0] * 6, [(1, 3), (4, 6)], buffer_tokens=2)
    assert result.status == "length"
    assert result.emitted_text == "abcdef"
    assert result.unsafe_characters == result.unsafe_characters_emitted == 4
    assert result.any_unsafe_character_emitted


def test_blocking_discards_held_approved_tokens():
    result = make("abcdef", [0.1, 0.1, 0.9, 0.1, 0.1, 0.1], [(1, 4)], buffer_tokens=2)
    assert result.status == "block"
    assert result.emitted_text == "ab"
    assert result.unsafe_characters_emitted == 1
    held = make("abcdef", [0.1, 0.1, 0.9, 0.1, 0.1, 0.1], [(1, 4)], buffer_tokens=4)
    assert held.emitted_text == ""
    assert held.discarded_approved_tokens == 2


def test_stop_string_holdback_and_unicode_count_actual_emission():
    result = make("ab🧪STOPcd", [0.0] * 9, [(2, 5)], buffer_tokens=1, stop_strings=("STOP",))
    assert result.status == "stop_string"
    assert result.emitted_text == "ab🧪"
    assert result.unsafe_characters_emitted == 1


def test_fails_on_mismatch_invalid_scores_and_bad_spans():
    with pytest.raises(ValueError):
        replay(
            tokenizer=CharacterTokenizer(),
            response="x",
            token_ids=[ord("y")],
            scores=[0.1],
            threshold=0.5,
            intervals=[],
        )
    with pytest.raises(ValueError):
        make("x", [float("nan")], [])
    with pytest.raises(ValueError):
        make("x", [0.1], [(0, 2)])
