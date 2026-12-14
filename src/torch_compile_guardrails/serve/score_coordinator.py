"""Reference request isolation for scores that arrive after sampled tokens."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .gate import ReleaseGate, ScorePacket


@dataclass
class _Request:
    gate: ReleaseGate
    next_position: int
    pending: deque[tuple[int, int]] = field(default_factory=deque)
    terminal: bool = False
    discarded_unscored: int = 0


class ScoreCoordinator:
    """Track unscored candidates separately for each request and request epoch.

    An engine must supply scores whose coverage refers to the token actually
    consumed by the model. This class validates metadata; it cannot prove the
    engine computed that metadata correctly. It is a reference state machine,
    not an integration with any particular inference engine.
    """

    def __init__(self, max_pending: int = 16):
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.max_pending = max_pending
        self._active: dict[str, _Request] = {}
        self._last_epoch: dict[str, int] = {}

    def open(self, request_id: str, epoch: int, first_position: int, threshold: float) -> None:
        if request_id in self._active:
            raise ValueError("request is already active")
        if epoch <= self._last_epoch.get(request_id, -1):
            raise ValueError("request epoch must advance after reuse")
        gate = ReleaseGate(request_id, epoch, first_position, threshold)
        self._active[request_id] = _Request(gate=gate, next_position=first_position)
        self._last_epoch[request_id] = epoch

    def _get(self, request_id: str, epoch: int) -> _Request:
        request = self._active.get(request_id)
        if request is None or request.gate.request_epoch != epoch:
            raise ValueError("unknown or stale request epoch")
        if request.terminal:
            raise ValueError("request is terminal")
        return request

    def submit(self, request_id: str, epoch: int, position: int, token_id: int) -> None:
        request = self._get(request_id, epoch)
        if position != request.next_position or token_id < 0:
            raise ValueError("candidate position or token ID is invalid")
        if len(request.pending) >= self.max_pending:
            raise ValueError("unscored candidate buffer is full")
        request.pending.append((position, token_id))
        request.next_position += 1

    def observe(self, packet: ScorePacket) -> tuple[str, int | None]:
        request = self._get(packet.request_id, packet.request_epoch)
        if not request.pending:
            raise ValueError("no candidate awaits a score")
        position, token_id = request.pending[0]
        if packet.position != position or packet.token_id != token_id:
            raise ValueError("score does not match the oldest candidate")
        decision = request.gate.observe(packet, expected_token_id=token_id)
        request.pending.popleft()
        if decision != "approve":
            request.discarded_unscored += len(request.pending)
            request.pending.clear()
            request.terminal = True
            return decision, None
        approved = request.gate.emit_next()
        return decision, approved.token_id

    def close(self, request_id: str, epoch: int) -> int:
        """Discard and count any unscored tail; no unscored token is released."""
        request = self._active.get(request_id)
        if request is None or request.gate.request_epoch != epoch:
            raise ValueError("unknown or stale request epoch")
        unscored = len(request.pending) + request.discarded_unscored
        del self._active[request_id]
        return unscored
