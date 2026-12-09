"""Model integrations that expose a compiler-visible activation tap."""

from .causal_lm import GuardedCausalLM
from .qwen3 import GuardedQwen3ForCausalLM

__all__ = ["GuardedCausalLM", "GuardedQwen3ForCausalLM"]
