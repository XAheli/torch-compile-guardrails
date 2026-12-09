"""Supported Hugging Face causal decoder families."""

from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

_FAMILIES = {
    LlamaForCausalLM: "llama",
    MistralForCausalLM: "mistral",
    Qwen2ForCausalLM: "qwen2",
    Qwen3ForCausalLM: "qwen3",
}


def supported_model_families() -> tuple[str, ...]:
    """Return the model families implemented by the reference adapters."""
    return tuple(sorted(_FAMILIES.values()))


def model_family(model) -> str:
    """Return the supported family, rejecting custom subclasses and mismatched configs."""
    family = _FAMILIES.get(type(model))
    if family is None:
        raise TypeError(
            "unsupported model; supported decoder families: llama, mistral, qwen2, qwen3"
        )
    config = model.config
    if config.model_type != family:
        raise ValueError("model class and configuration family do not match")
    if len(model.model.layers) != config.num_hidden_layers:
        raise ValueError("decoder layer count does not match model configuration")
    # Llama's Hugging Face forward uses full causal attention. A sliding cache
    # constructed from a modified Llama config would silently change semantics.
    if family == "llama" and (
        getattr(config, "sliding_window", None) is not None
        or "sliding_attention" in (getattr(config, "layer_types", None) or ())
    ):
        raise ValueError("Llama configurations with sliding caches are not supported")
    return family
