"""A packed transfer must preserve token identity and FP32 score bits."""

import math
import struct

import pytest
import torch

from torch_compile_guardrails.serve import generate_with_commit_buffer
from torch_compile_guardrails.serve.observation import observe_token_score

from .test_commit_buffer import _guarded_model


@pytest.mark.parametrize(
    "bits",
    [
        0,
        1,
        0x007FFFFF,
        0x00800000,
        0x3F000000,
        0x3F7FFFFF,
        0x3F800000,
        0x7F800000,
        0x7FC00000,
        0x80000000,
        0xBF800000,
    ],
)
def test_packed_transfer_matches_host_scalar_conversion(bits):
    signed_bits = bits if bits < 2**31 else bits - 2**32
    score = torch.tensor(signed_bits, dtype=torch.int32).view(torch.float32)
    token = torch.tensor(2**40 + 123, dtype=torch.int64)
    observed_token, observed_score = observe_token_score(token, score)
    expected = score.item()
    assert observed_token == int(token.item())
    if math.isnan(expected):
        assert math.isnan(observed_score)
    else:
        assert struct.pack("<f", observed_score) == struct.pack("<f", expected)


def test_packed_transfer_rejects_wrong_types_or_shapes():
    with pytest.raises(ValueError, match="int64"):
        observe_token_score(torch.tensor([1], dtype=torch.int32), torch.tensor([0.5]))
    with pytest.raises(ValueError, match="float32"):
        observe_token_score(torch.tensor([1]), torch.tensor([0.5], dtype=torch.float64))
    with pytest.raises(ValueError, match="exactly one"):
        observe_token_score(torch.tensor([1, 2]), torch.tensor([0.5]))


def test_packed_reference_matches_separate_decisions_and_tokens():
    kwargs = {"max_new_tokens": 4, "threshold": 1.0, "unsafe_allow_unverified": True}
    separate = generate_with_commit_buffer(_guarded_model(), torch.tensor([[1, 7, 9]]), **kwargs)
    packed = generate_with_commit_buffer(
        _guarded_model(), torch.tensor([[1, 7, 9]]), observation_mode="packed", **kwargs
    )
    assert packed.released_token_ids == separate.released_token_ids
    assert [(v.token_id, v.score, v.decision) for v in packed.verified_tokens] == [
        (v.token_id, v.score, v.decision) for v in separate.verified_tokens
    ]


def test_packed_mode_does_not_bypass_policy_requirement():
    with pytest.raises(ValueError, match="experimental"):
        generate_with_commit_buffer(
            _guarded_model(),
            torch.tensor([[1]]),
            max_new_tokens=0,
            threshold=1.0,
            observation_mode="packed",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_gpu_transfer_matches_reference_for_sampled_fp32_bits():
    generator = torch.Generator().manual_seed(20261125)
    bits = torch.randint(-(2**31), 2**31 - 1, (256,), generator=generator, dtype=torch.int32)
    scores = bits.view(torch.float32).cuda()
    tokens = (torch.arange(256, dtype=torch.int64) + 2**40).cuda()
    for index in range(len(scores)):
        token, actual = observe_token_score(tokens[index], scores[index])
        expected = scores[index].item()
        assert token == tokens[index].item()
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert struct.pack("<f", actual) == struct.pack("<f", expected)
