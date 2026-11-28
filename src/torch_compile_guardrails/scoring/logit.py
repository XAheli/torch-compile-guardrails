"""Experimental paired FP32 logits and probabilities for calibration studies."""

from __future__ import annotations

import torch
from torch import nn


class LogitAndProbabilityScorer(nn.Module):
    """Return each final-position logit and its sigmoid from one shared dot product.

    The two-column result is an experimental diagnostic and is not accepted by
    the production-shaped release gate. Fit separate thresholds on an intended
    execution before comparing decisions in either domain.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        if weight.ndim != 1 or bias.ndim != 0:
            raise ValueError("expected vector weight and scalar bias")
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("probe parameters must be finite")
        self.register_buffer("weight", weight.detach().float().clone())
        self.register_buffer("bias", bias.detach().float().clone())

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if (
            activations.ndim != 3
            or activations.shape[1] < 1
            or activations.shape[-1] != self.weight.numel()
        ):
            raise ValueError("expected [batch, nonempty sequence, hidden] matching the probe")
        logits = activations[:, -1, :].float() @ self.weight + self.bias
        return torch.stack((logits, torch.sigmoid(logits)), dim=-1)
