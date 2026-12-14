"""Load an FP32 activation head for a patched vLLM model."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from torch import nn

from torch_compile_guardrails.scoring.mlp import MLPScorer
from torch_compile_guardrails.scoring.module import SafetyScorer


class SyntheticScorer(nn.Module):
    """Untrained scorer for exercising the transport contract."""

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(activations[:, -1, :].float().mean(dim=-1))


def load_scorer(hidden_size: int, layer: int, device: torch.device) -> nn.Module:
    path = os.environ["GUARDRAILS_PROBE_PATH"]
    backend = os.getenv("GUARDRAILS_HEAD_BACKEND", "native")
    if path != "synthetic-linear" and backend != "native":
        raise ValueError("non-native backends are available only for synthetic-linear")
    if path == "synthetic":
        return SyntheticScorer()
    if path == "synthetic-linear":
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with torch.device("cpu"):
                if backend == "external_cuda":
                    from torch_compile_guardrails.scoring.native_cuda import (
                        NativeCudaScorer,
                        load_external_cuda,
                    )

                    load_external_cuda()
                    scorer = NativeCudaScorer(hidden_size)
                elif backend == "strided_cuda":
                    from torch_compile_guardrails.scoring.strided_cuda import (
                        StridedCudaScorer,
                        load_strided_cuda,
                    )

                    load_strided_cuda()
                    scorer = StridedCudaScorer(hidden_size)
                else:
                    scorer = SafetyScorer(hidden_size, backend=backend)
                scorer.weight.copy_(torch.linspace(-0.01, 0.01, hidden_size))
                scorer.bias.zero_()
        finally:
            torch.set_default_dtype(old_dtype)
        return scorer.to(device=device, dtype=torch.float32).eval()
    model_id = os.getenv("GUARDRAILS_MODEL_ID")
    model_revision = os.getenv("GUARDRAILS_MODEL_REVISION")
    if not model_id or not model_revision:
        raise ValueError("checkpoint requires an explicit model ID and revision")
    expected_sha = os.environ["GUARDRAILS_PROBE_SHA256"]
    actual_sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("probe checkpoint SHA256 does not match")
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.device("cpu"):
            scorer = MLPScorer(
                path,
                expected_hidden_size=hidden_size,
                expected_layer=layer,
                expected_model_id=model_id,
                expected_model_revision=model_revision,
            )
    finally:
        torch.set_default_dtype(old_dtype)
    return scorer.to(device=device, dtype=torch.float32).eval()
