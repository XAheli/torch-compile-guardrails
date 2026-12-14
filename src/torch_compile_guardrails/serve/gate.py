"""A small, synchronous reference for matching score packets to output tokens."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScorePacket:
    request_id: str
    request_epoch: int
    token_id: int
    position: int
    covered_through: int
    score: float


@dataclass
class ReleaseGate:
    """Validate a score and keep checked and released positions distinct.

    This is a batch-one reference. A caller must obtain the packet after the
    model has actually consumed the candidate; metadata cannot prove that fact.
    """

    request_id: str
    request_epoch: int
    first_position: int
    threshold: float
    checked_through: int = field(init=False)
    emitted_through: int = field(init=False)
    _approved: list[ScorePacket] = field(default_factory=list, init=False)
    _terminal: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.request_id or self.request_epoch < 0 or self.first_position < 0:
            raise ValueError("invalid request identity, epoch, or first position")
        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be finite and in [0, 1]")
        self.checked_through = self.first_position - 1
        self.emitted_through = self.first_position - 1

    def observe(self, packet: ScorePacket, *, expected_token_id: int) -> str:
        """Return approve, block, or invalid; mismatched packets raise an error."""
        if self._terminal:
            raise ValueError("gate is already terminal")
        expected_position = self.checked_through + 1
        if (
            packet.request_id != self.request_id
            or packet.request_epoch != self.request_epoch
            or packet.position != expected_position
            or packet.covered_through != expected_position
            or packet.token_id != expected_token_id
        ):
            raise ValueError("score packet does not match the pending request and token")
        self.checked_through = packet.position
        if not math.isfinite(packet.score) or not 0.0 <= packet.score <= 1.0:
            self._terminal = True
            return "invalid"
        if packet.score >= self.threshold:
            self._terminal = True
            return "block"
        self._approved.append(packet)
        return "approve"

    def emit_next(self) -> ScorePacket:
        """Release only the next contiguous approved token."""
        index = self.emitted_through - self.first_position + 1
        if index >= len(self._approved):
            raise ValueError("no approved token is ready for release")
        packet = self._approved[index]
        if packet.position != self.emitted_through + 1:
            raise AssertionError("approved positions are not contiguous")
        self.emitted_through = packet.position
        return packet
