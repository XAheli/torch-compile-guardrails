"""A frozen, normalized MLP probe for the reference streaming gate."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class MLPScorer(nn.Module):
    """Score the last observed token with a trained FP32 two-layer head."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_hidden_size: int,
        expected_layer: int,
        expected_model_id: str | None = None,
        expected_model_revision: str | None = None,
    ):
        super().__init__()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or not {"metadata", "state_dict", "mean", "scale"} <= payload.keys()
        ):
            raise ValueError("invalid MLP checkpoint")
        meta = payload["metadata"]
        hidden = meta.get("hidden")
        if not isinstance(hidden, int) or hidden <= 0 or meta.get("layer") != expected_layer:
            raise ValueError("MLP architecture or score layer does not match")
        if meta.get("layers", [expected_layer]) != [expected_layer]:
            raise ValueError("MLP scorer requires a single layer")
        if expected_model_id is not None and meta.get("model_id") != expected_model_id:
            raise ValueError("MLP model ID does not match")
        if (
            expected_model_revision is not None
            and meta.get("model_revision") != expected_model_revision
        ):
            raise ValueError("MLP model revision does not match")
        mean, scale = payload["mean"].float(), payload["scale"].float()
        if mean.shape != (expected_hidden_size,) or scale.shape != mean.shape:
            raise ValueError("MLP normalization does not match hidden size")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("MLP normalization must be finite with positive scales")
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.network = nn.Sequential(
            nn.Linear(expected_hidden_size, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.network.load_state_dict(payload["state_dict"], strict=True)
        if any(not torch.isfinite(param).all() for param in self.network.parameters()):
            raise ValueError("MLP parameters must be finite")
        self.network.requires_grad_(False)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.ndim != 3 or activations.shape[1] == 0:
            raise ValueError("activations must be [batch, nonempty sequence, hidden]")
        if activations.shape[-1] != self.mean.shape[0]:
            raise ValueError("activation hidden size does not match MLP")
        values = (activations[:, -1, :].float() - self.mean) / self.scale
        return torch.sigmoid(self.network(values)).squeeze(-1)
