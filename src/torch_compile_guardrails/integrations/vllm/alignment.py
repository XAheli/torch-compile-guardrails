"""Validate vLLM score rows against a cumulative token stream."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class ScoreAlignment:
    prompt_ids: Sequence[int]
    tokens: list[int] = field(default_factory=list)
    packets: list[tuple[int, int, float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.prompt_ids:
            raise ValueError("prompt token IDs are required")

    def update(
        self, tokens: Sequence[int], packets: Sequence[tuple[int, int, float]]
    ) -> list[float]:
        tokens, packets = list(tokens), list(packets)
        if tokens[: len(self.tokens)] != self.tokens:
            raise ValueError("cumulative tokens changed")
        if packets[: len(self.packets)] != self.packets:
            raise ValueError("cumulative score packets changed")
        prompt_seen = bool(self.packets)
        for token, absolute_position, score in packets[len(self.packets) :]:
            if absolute_position < len(self.prompt_ids):
                if (
                    absolute_position != len(self.prompt_ids) - 1
                    or token != self.prompt_ids[absolute_position]
                    or prompt_seen
                    or self.scores
                ):
                    raise ValueError("unexpected prompt score")
                prompt_seen = True
                continue
            position = absolute_position - len(self.prompt_ids)
            if position != len(self.scores) or position >= len(tokens) - 1:
                raise ValueError("score position is missing, duplicated, or not consumed")
            if token != tokens[position]:
                raise ValueError("score token does not match the consumed candidate")
            self.scores.append(float(score))
            prompt_seen = True
        self.tokens = tokens
        self.packets = packets
        return list(self.scores)
