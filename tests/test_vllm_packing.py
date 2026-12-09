import numpy as np
import pytest
import torch

from torch_compile_guardrails.integrations.vllm.packing import pack_scores, unpack_scores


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
def test_score_and_metadata_bits_survive_packing(device):
    scores = torch.tensor([0.0, -0.0, 0.12345679, 1.0, float("nan"), float("inf")], device=device)
    ids = torch.tensor([0, 151935, 123, 5, 7, 9], device=device)
    positions = torch.tensor([0, 16383, 15, 20, 100, 200], device=device)
    packed = pack_scores(scores, ids, positions).cpu().numpy()
    decoded_scores, decoded_ids, decoded_positions = unpack_scores(packed)
    np.testing.assert_array_equal(
        decoded_scores.view(np.int32), scores.cpu().numpy().view(np.int32)
    )
    np.testing.assert_array_equal(decoded_ids, ids.cpu().numpy())
    np.testing.assert_array_equal(decoded_positions, positions.cpu().numpy())


def test_invalid_packed_shape_or_dtype_is_rejected():
    with pytest.raises(ValueError):
        unpack_scores(np.zeros((4, 2), dtype=np.int32))
    with pytest.raises(ValueError):
        unpack_scores(np.zeros((4, 3), dtype=np.float32))
