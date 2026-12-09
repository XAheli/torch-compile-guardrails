"""Select the last consumed row for each request in a flattened batch."""

import torch


def select_scoring_rows(activations: torch.Tensor, query_end: torch.Tensor) -> torch.Tensor:
    indices = (query_end.long() - 1).clamp(0, activations.shape[0] - 1)
    return activations.index_select(0, indices)


def select_residual_rows(
    hidden_states: torch.Tensor, residual: torch.Tensor, query_end: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = (query_end.long() - 1).clamp(0, hidden_states.shape[0] - 1)
    return hidden_states.index_select(0, indices) + residual.index_select(0, indices), indices


def reject_mismatched_scores(
    scores: torch.Tensor, selected_indices: torch.Tensor, expected_indices: torch.Tensor
) -> torch.Tensor:
    if (
        scores.ndim != 1
        or scores.shape != selected_indices.shape
        or scores.shape != expected_indices.shape
    ):
        raise ValueError("score and row-index shapes differ")
    return torch.where(
        selected_indices == expected_indices, scores, torch.full_like(scores, float("nan"))
    )
