import pytest
import torch

from torch_compile_guardrails.integrations.vllm.scorer import load_scorer


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_synthetic_linear_backends_have_matching_weights_and_scores(monkeypatch, device):
    monkeypatch.setenv("GUARDRAILS_PROBE_PATH", "synthetic-linear")
    inputs = torch.randn(7, 1, 128, device=device, dtype=torch.bfloat16)
    scores = []
    for backend in ("native", "custom_op", "triton_op"):
        monkeypatch.setenv("GUARDRAILS_HEAD_BACKEND", backend)
        scorer = load_scorer(128, 2, torch.device(device))
        scores.append(scorer(inputs))
        assert scorer.weight.dtype == torch.float32
    for score in scores[1:]:
        torch.testing.assert_close(score, scores[0], atol=2e-6, rtol=2e-6)


def test_checkpoint_rejects_unsupported_backend_and_missing_identity(monkeypatch):
    monkeypatch.setenv("GUARDRAILS_PROBE_PATH", "unused.pt")
    monkeypatch.setenv("GUARDRAILS_HEAD_BACKEND", "custom_op")
    with pytest.raises(ValueError, match="non-native backends"):
        load_scorer(128, 2, torch.device("cpu"))
    monkeypatch.setenv("GUARDRAILS_HEAD_BACKEND", "native")
    monkeypatch.delenv("GUARDRAILS_MODEL_ID", raising=False)
    monkeypatch.delenv("GUARDRAILS_MODEL_REVISION", raising=False)
    with pytest.raises(ValueError, match="model ID and revision"):
        load_scorer(128, 2, torch.device("cpu"))
