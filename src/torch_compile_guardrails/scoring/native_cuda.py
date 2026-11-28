"""Opt-in opaque custom op backed by this project's C++/CUDA extension.

Call ``load_external_cuda`` before graph capture or timing. The extension is
built on first use and requires a compatible local CUDA toolkit. This inference
operator has no CPU or autograd implementation.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch import nn


@lru_cache(maxsize=1)
def load_external_cuda():
    """Build/load the separate CUDA extension once; never silently fall back."""
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "native_cuda_src"
    return load(
        name="guardrails_external_cuda_v1",
        sources=[str(source / "activation_score.cpp"), str(source / "activation_score.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


@torch.library.custom_op(
    "guardrails::external_cuda_activation_score", mutates_args=(), device_types="cuda"
)
def external_cuda_activation_score(
    activations: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return load_external_cuda().activation_score(activations, weight, bias)


@external_cuda_activation_score.register_fake
def _external_cuda_activation_score_fake(
    activations: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    torch._check(activations.ndim == 3)
    torch._check(activations.shape[1] > 0)
    torch._check(weight.ndim == 1)
    torch._check(bias.ndim == 0)
    torch._check(activations.shape[2] == weight.shape[0])
    torch._check(activations.device.type == "cuda")
    torch._check(activations.device == weight.device and activations.device == bias.device)
    allowed = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    torch._check(activations.dtype in allowed)
    torch._check(weight.dtype in allowed and bias.dtype in allowed)
    return activations.new_empty((activations.shape[0],), dtype=torch.float32)


class NativeCudaScorer(nn.Module):
    """Frozen linear probe with an opt-in external CUDA scoring kernel."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.weight = nn.Parameter(torch.empty(hidden_size), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(()), requires_grad=False)
        nn.init.normal_(self.weight, std=hidden_size**-0.5)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        return external_cuda_activation_score(activations, self.weight, self.bias)
