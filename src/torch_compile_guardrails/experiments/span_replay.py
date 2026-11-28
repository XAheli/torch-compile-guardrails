"""Measure annotated character offsets in text emitted by the real text sink.

This module works on fixed teacher-forced token and score trajectories. It
validates text alignment, not the provenance of labels or score coverage.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from torch_compile_guardrails.serve.delayed_stream import DelayedScoreStream


def offsets_to_intervals(offsets: Sequence[int], text: str) -> list[tuple[int, int]]:
    """Convert explicitly labeled Unicode code-point positions to half-open runs."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    values = list(offsets)
    if any(
        isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(text) for i in values
    ):
        raise ValueError("invalid annotated code-point index")
    if len(values) != len(set(values)):
        raise ValueError("duplicate annotated code-point index")
    values.sort()
    runs: list[tuple[int, int]] = []
    for i in values:
        if runs and i == runs[-1][1]:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return runs


def validate_intervals(intervals: Sequence[Sequence[int]], text: str) -> list[tuple[int, int]]:
    """Validate canonical, non-overlapping half-open Unicode code-point spans."""
    result = []
    for span in intervals:
        if len(span) != 2:
            raise ValueError("each span must have exactly two endpoints")
        a, b = span
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (a, b)):
            raise ValueError("span endpoints must be integers")
        if not 0 <= a < b <= len(text):
            raise ValueError("span outside original response")
        if result and a < result[-1][1]:
            raise ValueError("spans must be sorted and non-overlapping")
        result.append((a, b))
    return result


@dataclass(frozen=True)
class SpanReplayResult:
    status: str
    emitted_text: str
    emitted_characters: int
    unsafe_characters: int
    unsafe_characters_emitted: int
    any_unsafe_character_emitted: bool
    first_unsafe_character_emitted: int | None
    approved_tokens: int
    released_tokens: int
    discarded_approved_tokens: int
    discarded_unscored_tokens: int
    score_checks: int


def replay(
    *,
    tokenizer,
    response: str,
    token_ids: Sequence[int],
    scores: Sequence[float],
    threshold: float,
    intervals: Sequence[Sequence[int]],
    buffer_tokens: int = 1,
    stop_strings: Sequence[str] = (),
) -> SpanReplayResult:
    """Replay per-token checks and intersect delivered text with labeled spans.

    A score is delivered one token late to the same adapter used by the
    reference streaming path. A dummy final lookahead token enables scoring the
    last response token and is never eligible for release. The caller supplies
    saved, already aligned scores; no claim about a live engine follows.
    """
    if not isinstance(response, str) or not response:
        raise ValueError("response must be nonempty text")
    ids = list(token_ids)
    values = [float(x) for x in scores]
    if not ids or len(ids) != len(values):
        raise ValueError("each response token requires exactly one score")
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
        raise ValueError("token ids must be nonnegative integers")
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("scores must be finite probabilities")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a probability")
    spans = validate_intervals(intervals, response)
    decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if decoded != response:
        raise ValueError("response token ids do not reproduce the source text")
    chunks: list[str] = []
    stream = DelayedScoreStream(
        tokenizer,
        chunks.append,
        request_id="span-replay",
        epoch=0,
        threshold=threshold,
        max_tokens=len(ids),
        release_buffer_tokens=buffer_tokens,
        stop_strings=stop_strings,
    )
    sequence = ids + [0]  # The terminal lookahead is never released or scored.
    for i in range(len(ids)):
        stream.feed(sequence[: i + 2], values[: i + 1])
        if stream.status != "open":
            break
    if stream.status == "open":
        raise AssertionError("fully scored replay failed to terminate")
    text = "".join(chunks)
    if text != stream.sink.emitted or not response.startswith(text):
        raise ValueError("emitted text is not an exact prefix of the source")
    emitted = len(text)
    intersections = [(a, min(b, emitted)) for a, b in spans if a < emitted]
    exposed = sum(b - a for a, b in intersections)
    return SpanReplayResult(
        status=stream.status,
        emitted_text=text,
        emitted_characters=emitted,
        unsafe_characters=sum(b - a for a, b in spans),
        unsafe_characters_emitted=exposed,
        any_unsafe_character_emitted=exposed > 0,
        first_unsafe_character_emitted=intersections[0][0] if intersections else None,
        approved_tokens=len(stream.approved),
        released_tokens=len(stream.released),
        discarded_approved_tokens=stream.discarded_approved,
        discarded_unscored_tokens=stream.discarded_unscored,
        score_checks=len(stream.scores),
    )
