import pytest
import torch

from torch_compile_guardrails.models.singprobe_adapter import normalize_taps


def test_normalize_taps_uses_independent_float32_rms() -> None:
    a = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]], dtype=torch.bfloat16)
    b = torch.tensor([[[30.0, 40.0], [1.0, -1.0]]], dtype=torch.bfloat16)
    actual = normalize_taps([a, b])
    expected = torch.cat(
        [
            (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
            for x in (a, b)
        ],
        -1,
    )
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[0, 0, :2], actual[0, 0, 2:])
    assert torch.isfinite(actual).all()


def test_normalize_taps_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        normalize_taps([])
    with pytest.raises(ValueError):
        normalize_taps([torch.zeros(1, 2), torch.zeros(1, 3)])
    with pytest.raises(ValueError):
        normalize_taps([torch.zeros(1, 2)], eps=0)
