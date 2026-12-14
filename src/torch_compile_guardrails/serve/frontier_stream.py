"""Causal three-level reference release policy."""

from collections.abc import Sequence

from .adaptive_stream import PolicyDelayedScoreStream


class ThreeLevelDelayedScoreStream(PolicyDelayedScoreStream):
    """Select buffer size from the current score and the fixed stop threshold."""

    def __init__(self, *args, threshold: float, **kwargs):
        super().__init__(*args, policy="adaptive", threshold=threshold, **kwargs)

    def _width(self, tokens: Sequence[int], index: int, score: float) -> int:
        if score >= 0.8 * self.stop_threshold:
            return 64
        if score >= 0.5 * self.stop_threshold:
            return 16
        return 1
