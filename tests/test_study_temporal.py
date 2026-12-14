import torch

from torch_compile_guardrails.experiments.study.temporal import TemporalHead


def test_gru_scores_do_not_depend_on_future_tokens_or_other_requests():
    torch.manual_seed(7)
    model = TemporalHead(6, 4, "gru").eval()
    sequence = torch.randn(1, 9, 6)
    other = torch.randn(1, 9, 6)
    with torch.no_grad():
        full = model(sequence)
        prefix = model(sequence[:, :5])
        together = model(torch.cat([sequence, other]))
        after_other = model(sequence)
    assert torch.allclose(full[:, :5], prefix, atol=1e-6)
    assert torch.allclose(full[0], together[0], atol=1e-6)
    assert torch.allclose(full, after_other, atol=1e-6)
