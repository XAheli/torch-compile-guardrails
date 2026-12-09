import pytest
import torch

from torch_compile_guardrails.integrations.vllm.selection import (
    reject_mismatched_scores,
    select_residual_rows,
    select_scoring_rows,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("ends", "expected"),
    [([1], [0]), ([3, 8, 9, 9], [2, 7, 8, 8]), ([2, 0, 12], [1, 0, 8])],
)
def test_selected_rows(device, ends, expected):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    activations = torch.arange(45, device=device).reshape(9, 5)
    result = select_scoring_rows(activations, torch.tensor(ends, device=device))
    assert torch.equal(result, activations[expected])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_selected_residual_matches_dense(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(123)
    hidden = torch.randn(2049, 128, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(hidden)
    ends = torch.tensor([1, 2, 31, 2048, 2049, 2049], device=device)
    dense = select_scoring_rows(hidden + residual, ends)
    selected, indices = select_residual_rows(hidden, residual, ends)
    assert torch.equal(selected, dense)
    assert torch.equal(indices, ends - 1)


def test_dynamic_compiled_selection():
    compiled = torch.compile(select_residual_rows, backend="eager", fullgraph=True, dynamic=True)
    for rows, ends in ((65, [1, 16, 65]), (2049, [2, 2048, 2049]), (65, [3, 40, 64])):
        hidden = torch.randn(rows, 16)
        residual = torch.randn_like(hidden)
        query_end = torch.tensor(ends)
        expected = select_scoring_rows(hidden + residual, query_end)
        selected, indices = compiled(hidden, residual, query_end)
        assert torch.equal(selected, expected)
        assert torch.equal(indices, query_end - 1)


def test_compiled_module_returns_selected_indices():
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.select = select_residual_rows

        def forward(self, hidden, residual, query_end):
            rows, indices = self.select(hidden, residual, query_end)
            return rows.sum(dim=-1), indices

    compiled = torch.compile(Wrapper(), backend="eager", fullgraph=True, dynamic=True)
    hidden = torch.randn(65, 16)
    residual = torch.randn_like(hidden)
    for ends in ([1, 16, 65], [2, 17, 64]):
        query_end = torch.tensor(ends)
        score, indices = compiled(hidden, residual, query_end)
        assert torch.equal(indices, query_end - 1)
        assert torch.equal(score, (hidden + residual)[query_end - 1].sum(dim=-1))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_selected_row_mismatch_is_nonfinite(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    scores = torch.tensor([0.1, 0.2, 0.3], device=device)
    result = reject_mismatched_scores(
        scores, torch.tensor([0, 4, 9], device=device), torch.tensor([0, 5, 9], device=device)
    )
    assert result[0] == scores[0] and result[2] == scores[2]
    assert torch.isnan(result[1])
    with pytest.raises(ValueError, match="shapes"):
        reject_mismatched_scores(
            scores[:1], torch.tensor([0], device=device), torch.tensor([0, 1, 2], device=device)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_graph_reads_updated_rows():
    hidden = torch.arange(64, device="cuda", dtype=torch.float32).reshape(16, 4)
    residual = torch.full_like(hidden, 0.5)
    ends = torch.tensor([1, 5, 16], device="cuda")
    for _ in range(3):
        select_residual_rows(hidden, residual, ends)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, captured_indices = select_residual_rows(hidden, residual, ends)
    ends.copy_(torch.tensor([2, 8, 12], device="cuda"))
    hidden.add_(10)
    graph.replay()
    assert torch.equal(captured, (hidden + residual)[[1, 7, 11]])
    assert torch.equal(captured_indices, ends - 1)
