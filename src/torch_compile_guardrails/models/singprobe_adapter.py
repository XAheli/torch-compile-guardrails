"""Input preprocessing used by the released SingProbe serving forks."""

from __future__ import annotations

import torch


def normalize_taps(states: list[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalize each tapped hidden state in float32, then join in tap order."""
    if not states or eps <= 0 or any(state.shape != states[0].shape for state in states):
        raise ValueError("expected nonempty, shape-aligned states and positive epsilon")
    normalized = []
    for state in states:
        value = state.float()
        normalized.append(
            (value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)).to(state.dtype)
        )
    return torch.cat(normalized, dim=-1)
