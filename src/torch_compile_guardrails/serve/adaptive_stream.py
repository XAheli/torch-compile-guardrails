"""Reference policies for releasing an already scored token stream."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .delayed_stream import DelayedScoreStream

_SENTENCE_END = re.compile(r"[.!?](?:[\s\"'\u2019\u201d)\]]*)$")


class PolicyDelayedScoreStream(DelayedScoreStream):
    """Apply a fixed, sentence, or score-dependent release buffer.

    This preserves the delayed-score adapter's requirement that each released
    token was scored, including when an engine sends multiple scores in one
    event. It is an experimental reference, not an engine integration.
    """

    def __init__(self, *args, policy: str, threshold: float, **kwargs):
        widths = {"fixed-1": 1, "fixed-16": 16, "fixed-64": 64}
        if policy not in {*widths, "adaptive", "sentence"}:
            raise ValueError("unknown release policy")
        self.policy = policy
        self.stop_threshold = threshold
        super().__init__(
            *args,
            threshold=threshold,
            release_buffer_tokens=widths.get(policy, 1),
            **kwargs,
        )

    def _width(self, tokens: Sequence[int], index: int, score: float) -> int:
        if self.policy == "adaptive":
            return 64 if score >= 0.8 * self.stop_threshold else 1
        if self.policy == "sentence":
            prefix = self.sink.tokenizer.decode(
                tokens[: index + 1],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            # Incomplete Unicode cannot establish a valid boundary.
            return (
                1
                if "\ufffd" not in prefix and _SENTENCE_END.search(prefix)
                else self.max_tokens + 1
            )
        return {"fixed-1": 1, "fixed-16": 16, "fixed-64": 64}[self.policy]

    def feed(self, tokens: Sequence[int], scores: Sequence[float], *, engine_finished=False):
        """Apply the current policy to each score as it becomes available."""
        if self.status != "open":
            raise ValueError("stream is terminal")
        tokens, scores = list(tokens), list(scores)
        if (
            tokens[: len(self.received)] != self.received
            or scores[: len(self.scores)] != self.scores
            or len(tokens) > self.max_tokens + 1
            or len(scores) > max(0, len(tokens) - 1)
        ):
            return super().feed(tokens, scores, engine_finished=engine_finished)
        try:
            for i in range(len(self.scores), min(len(scores), self.max_tokens)):
                self.release_buffer_tokens = self._width(tokens, i, float(scores[i]))
                count = max(len(self.received), i + 2)
                status = super().feed(tokens[:count], scores[: i + 1])
                if status != "open":
                    return status
            return super().feed(tokens, scores, engine_finished=engine_finished)
        except BaseException:
            if self.status == "open":
                self._finish("error")
            raise
