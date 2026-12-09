"""Pack FP32 scores and int32 metadata into one device-to-host transfer."""

import numpy as np
import torch


def pack_scores(
    scores: torch.Tensor, token_ids: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    if scores.dtype != torch.float32 or scores.ndim != 1:
        raise ValueError("scores must be one-dimensional FP32")
    if scores.shape != token_ids.shape or scores.shape != positions.shape:
        raise ValueError("score and metadata shapes differ")
    return torch.stack((scores.view(torch.int32), token_ids.int(), positions.int()), dim=-1)


def unpack_scores(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if packed.dtype != np.int32 or packed.ndim != 2 or packed.shape[1] != 3:
        raise ValueError("packed scores must have shape [batch, 3] and dtype int32")
    return packed[:, 0].copy().view(np.float32), packed[:, 1], packed[:, 2]
