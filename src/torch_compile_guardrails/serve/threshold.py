"""FP32 device decisions with the reference gate's threshold semantics."""

from __future__ import annotations

import math
import struct

import torch
from torch import nn


def fp32_cutoff_for_ge(threshold: float) -> float:
    """Smallest nonnegative FP32 value greater than or equal to threshold.

    A host threshold may lie between two FP32 scores. Rounding it to nearest
    before ``score >= threshold`` can change the reference host decision. The
    upward representable cutoff preserves that decision for finite FP32 scores.
    """
    value = float(threshold)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    rounded = struct.unpack("<f", struct.pack("<I", bits))[0]
    if rounded < value:
        rounded = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
    return float(rounded)


class DeviceScorePolicy(nn.Module):
    """Return ``(blocked, invalid)`` tensors for a frozen host threshold.

    Inputs must be FP32 probabilities. Invalid scores fail closed and are also
    returned separately, so callers can retain the reference gate's ``invalid``
    reason. This operator does not validate token identity or release text.
    """

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.cutoff = fp32_cutoff_for_ge(self.threshold)

    def forward(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if scores.dtype != torch.float32:
            raise TypeError("device score policy requires FP32 scores")
        invalid = ~torch.isfinite(scores) | (scores < 0.0) | (scores > 1.0)
        return invalid | (scores >= self.cutoff), invalid
