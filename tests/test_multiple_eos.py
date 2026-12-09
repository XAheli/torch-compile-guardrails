"""EOS alternatives still receive a score before any release."""

import pytest
import torch

from torch_compile_guardrails.models import GuardedCausalLM
from torch_compile_guardrails.serve import generate_with_commit_buffer

from .test_generic_models import _model


@pytest.mark.parametrize("family", ["qwen3", "qwen2", "llama", "mistral"])
def test_alternative_eos_is_scored_before_release(family):
    model = GuardedCausalLM(_model(family), score_layer=0).eval()
    prompt = torch.tensor([[1, 7, 9]])
    with torch.no_grad():
        logits, _ = model(prompt)
    candidate = int(logits[:, -1, :].argmax())
    seen = []
    result = generate_with_commit_buffer(
        model,
        prompt,
        max_new_tokens=3,
        threshold=1.0,
        eos_token_id=[(candidate + 1) % 64, candidate],
        on_release=seen.append,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "eos"
    assert [token.token_id for token in seen] == [candidate]
    assert seen[0].absolute_position == seen[0].score_covers_through_position == 3


@pytest.mark.parametrize("eos", [True, -1, [0, -1], [0, True], "2"])
def test_malformed_eos_is_rejected(eos):
    model = GuardedCausalLM(_model("llama"), score_layer=0).eval()
    with pytest.raises(ValueError, match="EOS"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1]]),
            max_new_tokens=1,
            threshold=1.0,
            eos_token_id=eos,
            unsafe_allow_unverified=True,
        )
