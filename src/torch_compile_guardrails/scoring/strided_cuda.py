"""Opt-in CUDA scorer that reads strided last-token activations directly."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from .native_cuda import NativeCudaScorer


@lru_cache(maxsize=1)
def load_strided_cuda():
    """Build/load the opt-in strided extension before capture or measurement."""
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "native_cuda_src"
    return load(
        name="guardrails_strided_cuda_v1",
        sources=[str(source / "activation_score.cpp"), str(source / "strided_activation_score.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


@torch.library.custom_op(
    "guardrails::strided_cuda_activation_score", mutates_args=(), device_types="cuda"
)
def strided_cuda_activation_score(
    activations: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return load_strided_cuda().activation_score(activations, weight, bias)


@strided_cuda_activation_score.register_fake
def _strided_cuda_activation_score_fake(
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


class StridedCudaScorer(NativeCudaScorer):
    """Inference scorer with the same parameters but stride-aware CUDA loads."""

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        return strided_cuda_activation_score(activations, self.weight, self.bias)
