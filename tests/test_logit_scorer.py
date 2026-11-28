"""Check a shared logit/sigmoid head independently of model quality."""

import pytest
import torch

from torch_compile_guardrails.scoring.logit import LogitAndProbabilityScorer


def test_shared_dot_product_matches_reference_and_sigmoid():
    torch.manual_seed(3)
    activations = torch.randn(4, 7, 16, dtype=torch.bfloat16)
    weight, bias = torch.randn(16), torch.tensor(0.25)
    scorer = LogitAndProbabilityScorer(weight, bias)
    output = scorer(activations)
    logits = activations[:, -1, :].float() @ weight + bias
    torch.testing.assert_close(output[:, 0], logits, atol=0, rtol=0)
    torch.testing.assert_close(output[:, 1], torch.sigmoid(logits), atol=0, rtol=0)


def test_invalid_probe_and_shape_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        LogitAndProbabilityScorer(torch.tensor([float("inf")]), torch.tensor(0.0))
    scorer = LogitAndProbabilityScorer(torch.zeros(4), torch.tensor(0.0))
    with pytest.raises(ValueError, match="matching"):
        scorer(torch.zeros(1, 2, 3))
