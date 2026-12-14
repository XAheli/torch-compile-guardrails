"""Backward-compatible Qwen3-specific wrapper."""

from .causal_lm import GuardedCausalLM
from .registry import model_family


class GuardedQwen3ForCausalLM(GuardedCausalLM):
    """Run Qwen3 with the legacy final-tensor-position scoring behavior."""

    _pool_last_nonpadding = False

    def __init__(self, causal_lm, **kwargs):
        if model_family(causal_lm) != "qwen3":
            raise TypeError("GuardedQwen3ForCausalLM requires a Qwen3 model")
        super().__init__(causal_lm, **kwargs)
