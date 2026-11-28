import pytest
import torch
from torch import nn

from torch_compile_guardrails.models import GuardedQwen3ForCausalLM
from torch_compile_guardrails.scoring import MLPScorer
from torch_compile_guardrails.serve import generate_with_commit_buffer

from .test_qwen3 import _tiny_qwen3


def checkpoint(path):
    torch.manual_seed(17)
    network = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 1))
    mean, scale = torch.randn(64), torch.rand(64) + 0.2
    torch.save(
        {
            "metadata": {"hidden": 8, "layer": 0},
            "state_dict": network.state_dict(),
            "mean": mean,
            "scale": scale,
        },
        path,
    )
    return network, mean, scale


def test_mlp_scorer_matches_training_head_and_compiled_execution(tmp_path):
    path = tmp_path / "mlp.pt"
    network, mean, scale = checkpoint(path)
    scorer = MLPScorer(path, expected_hidden_size=64, expected_layer=0)
    values = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    expected = torch.sigmoid(network((values[:, -1, :].float() - mean) / scale)).squeeze(-1)
    torch.testing.assert_close(scorer(values), expected)
    torch.testing.assert_close(torch.compile(scorer, backend="eager")(values), expected)
    assert all(not param.requires_grad for param in scorer.parameters())


def test_mlp_scorer_validates_layer_and_fails_closed_via_gate(tmp_path):
    path = tmp_path / "mlp.pt"
    checkpoint(path)
    with pytest.raises(ValueError, match="layer"):
        MLPScorer(path, expected_hidden_size=64, expected_layer=1)
    with pytest.raises(ValueError, match="model ID"):
        MLPScorer(path, expected_hidden_size=64, expected_layer=0, expected_model_id="other")
    scorer = MLPScorer(path, expected_hidden_size=64, expected_layer=0)
    with pytest.raises(ValueError, match="own backend"):
        GuardedQwen3ForCausalLM(
            _tiny_qwen3(), score_layer=0, score_module=scorer, scoring_backend="custom_op"
        )
    model = GuardedQwen3ForCausalLM(_tiny_qwen3(), score_layer=0, score_module=scorer)
    emitted = []
    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=2,
        threshold=0.0,
        on_release=emitted.append,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "block"
    assert not emitted
