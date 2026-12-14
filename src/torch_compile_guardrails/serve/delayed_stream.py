"""Reference adapter for engines returning a score one sampled token late.

This adapter requires a validated engine contract: score i is for token i,
and is returned after sampling token i+1. It cannot establish that contract.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

from .gate import ScorePacket
from .score_coordinator import ScoreCoordinator
from .text_stream import ApprovedTextSink


class DelayedScoreStream:
    """Enforce release for one non-speculative request with one lookahead token.

    Request ``max_tokens + 1`` with engine EOS stopping disabled; the lookahead
    supplies the last visible token's score and is never released. Apply EOS
    and stop strings after approval. The caller must validate score coverage,
    calibration and globally unique engine request IDs/epochs.
    """

    def __init__(
        self,
        tokenizer,
        on_text: Callable[[str], None],
        *,
        request_id: str,
        epoch: int,
        threshold: float,
        max_tokens: int,
        eos_token_ids: Sequence[int] = (),
        stop_strings: Sequence[str] = (),
        release_buffer_tokens: int = 1,
    ):
        if max_tokens < 1 or release_buffer_tokens < 1:
            raise ValueError("max_tokens and release_buffer_tokens must be positive")
        self.request_id, self.epoch = request_id, epoch
        self.max_tokens = max_tokens
        self.eos_token_ids = frozenset(eos_token_ids)
        self.coordinator = ScoreCoordinator(max_pending=max_tokens + 1)
        self.coordinator.open(request_id, epoch, 0, threshold)
        self.sink = ApprovedTextSink(tokenizer, on_text, stop_strings)
        self.received: list[int] = []
        self.scores: list[float] = []
        self.approved: list[int] = []
        self.released: list[int] = []
        self.release_buffer_tokens = release_buffer_tokens
        self._held: deque[int] = deque()
        self.submitted = 0
        self.status = "open"
        self.discarded_unscored = 0
        self.discarded_approved = 0

    def _finish(self, status: str, *, complete: bool = False):
        if self.status != "open":
            return
        self.status = status
        self.discarded_approved += len(self._held)
        self._held.clear()
        self.discarded_unscored = self.coordinator.close(self.request_id, self.epoch)
        self.sink.finish(complete=complete)

    def _release_held(self) -> bool:
        while self._held:
            token = self._held.popleft()
            stopped = self.sink.push(token)
            self.released.append(token)
            if stopped:
                self._finish("stop_string")
                return True
        return False

    def cancel(self):
        """Stop delivery; late packets are rejected by this terminal session."""
        self._finish("cancelled")

    def timeout(self):
        self._finish("timeout")

    def finish_incomplete(self):
        """Close an engine stream that ended before all candidates were scored."""
        self._finish("unscored_tail")

    def feed(self, tokens: Sequence[int], scores: Sequence[float], *, engine_finished=False):
        """Consume cumulative engine output and return the current status.

        Exceptions terminate the stream before propagating. Already emitted
        approved text cannot be recalled; no pending text is flushed on error.
        """
        if self.status != "open":
            raise ValueError("stream is terminal")
        try:
            tokens, scores = list(tokens), list(scores)
            if (
                tokens[: len(self.received)] != self.received
                or scores[: len(self.scores)] != self.scores
            ):
                raise ValueError("engine output is not cumulative and monotone")
            if len(tokens) > self.max_tokens + 1 or len(scores) > max(0, len(tokens) - 1):
                raise ValueError("engine output violates the one-token delay contract")
            if any(not isinstance(token, int) or token < 0 for token in tokens):
                raise ValueError("invalid token id")
            self.received = tokens
            limit = min(len(tokens), self.max_tokens)
            while self.submitted < limit:
                self.coordinator.submit(
                    self.request_id, self.epoch, self.submitted, tokens[self.submitted]
                )
                self.submitted += 1
            for i in range(len(self.scores), min(len(scores), self.max_tokens)):
                score = float(scores[i])
                decision, approved = self.coordinator.observe(
                    ScorePacket(self.request_id, self.epoch, tokens[i], i, i, score)
                )
                self.scores.append(score)
                if decision != "approve":
                    self._finish(decision)
                    return self.status
                if approved != tokens[i]:
                    raise AssertionError("score does not match the approved token")
                self.approved.append(approved)
                self._held.append(approved)
                eos = approved in self.eos_token_ids
                length = len(self.approved) == self.max_tokens
                if (
                    len(self._held) >= self.release_buffer_tokens or eos or length
                ) and self._release_held():
                    return self.status
                if eos or length:
                    self._finish("eos" if eos else "length", complete=True)
                    return self.status
            if engine_finished:
                self._finish("unscored_tail")
            return self.status
        except BaseException:
            if self.status == "open":
                self._finish("error")
            else:
                self.status = "error"
            raise
