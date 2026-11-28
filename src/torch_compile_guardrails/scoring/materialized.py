"""Explicit final-token materialization for comparing score implementations."""

from __future__ import annotations

import torch
from torch import nn


@torch.library.custom_op("guardrails::materialize_score_input", mutates_args=())
def materialize_score_input(activations: torch.Tensor) -> torch.Tensor:
    """Clone the final token to enforce a fresh, contiguous score input."""
    if activations.ndim != 3 or activations.shape[1] == 0:
        raise ValueError("activations must be [batch, nonempty sequence, hidden]")
    return activations[:, -1:, :].clone(memory_format=torch.contiguous_format)


@materialize_score_input.register_fake
def _materialize_score_input_fake(activations: torch.Tensor) -> torch.Tensor:
    torch._check(activations.ndim == 3)
    torch._check(activations.shape[1] > 0)
    return torch.empty(
        (activations.shape[0], 1, activations.shape[2]),
        device=activations.device,
        dtype=activations.dtype,
    )


class MaterializedScorer(nn.Module):
    """Run an inference scorer on a materialized final-token activation.

    This boundary prevents its consumer from receiving an unmaterialized fused
    intermediate. It does not enforce eager/compiled parity for the backbone.
    The custom op has no autograd implementation.
    """

    def __init__(self, scorer: nn.Module) -> None:
        super().__init__()
        self.scorer = scorer

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        return self.scorer(materialize_score_input(activations))
