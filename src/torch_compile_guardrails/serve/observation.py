"""Experimental single-transfer observation of a token and FP32 score."""

from __future__ import annotations

import struct

import torch


def observe_token_score(token: torch.Tensor, score: torch.Tensor) -> tuple[int, float]:
    """Copy exact int64 token and FP32 score bits to the host in one packet.

    This adds device-side packing operations. It is opt-in until a matched
    end-to-end benchmark demonstrates a benefit. It does not validate token
    identity, score coverage or serving policy.
    """
    if token.numel() != 1 or token.dtype != torch.int64:
        raise ValueError("token must contain exactly one int64")
    if score.numel() != 1 or score.dtype != torch.float32:
        raise ValueError("score must contain exactly one float32")
    if token.device != score.device:
        raise ValueError("token and score must share a device")
    score_bits = score.reshape(()).view(torch.int32).to(dtype=torch.int64)
    packet = torch.stack((token.reshape(()), score_bits)).cpu().tolist()
    score_value = struct.unpack("<f", struct.pack("<I", packet[1] & 0xFFFFFFFF))[0]
    return int(packet[0]), score_value
