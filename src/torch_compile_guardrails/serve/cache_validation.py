"""Validate the empty-cache contract of the reference generation APIs."""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache, DynamicCache, StaticCache


def validate_initial_cache(
    cache: Cache | None, model, prompt_ids: torch.Tensor, max_new_tokens: int
) -> None:
    """Reject prior state and incompatible initialized storage before prefill.

    Only ordinary, non-offloaded Qwen caches are supported. Cache versions
    differ in how they track length: also inspect every key and value on reuse.
    This is deliberately a one-time, synchronizing reference check. An empty
    uninitialized cache carries insufficient metadata to prove its config;
    callers must construct it from the same model configuration.
    """
    if cache is None:
        return
    if type(cache) not in (StaticCache, DynamicCache) or getattr(cache, "offloading", False):
        raise ValueError("initial cache must be a non-offloaded StaticCache or DynamicCache")
    config = model.causal_lm.config
    layers = cache.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("initial cache layer count does not match model configuration")
    if type(cache) is StaticCache:
        capacities = [getattr(layer, "max_cache_len", None) for layer in layers]
        if not capacities or any(not isinstance(value, int) for value in capacities):
            raise ValueError("initial static cache has unsupported layer capacities")
        capacity = min(capacities)
        required = prompt_ids.shape[1] + max_new_tokens
        if capacity < required:
            raise ValueError(
                f"initial cache capacity {capacity} is smaller than required {required}"
            )

    parameter = next(model.causal_lm.parameters())
    if prompt_ids.device != parameter.device:
        raise ValueError("prompt device does not match the model")
    for index, layer in enumerate(layers):
        if not getattr(layer, "is_initialized", False):
            continue
        keys, values = layer.keys, layer.values
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise ValueError(f"initial cache layer {index} has unsupported storage")
        if keys.device != parameter.device or values.device != parameter.device:
            raise ValueError(f"initial cache layer {index} device does not match model")
        if keys.dtype != parameter.dtype or values.dtype != parameter.dtype:
            raise ValueError(f"initial cache layer {index} dtype does not match model")
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        expected_prefix = (prompt_ids.shape[0], config.num_key_value_heads)
        if (
            keys.ndim != 4
            or values.shape != keys.shape
            or keys.shape[:2] != expected_prefix
            or keys.shape[-1] != head_dim
        ):
            raise ValueError(f"initial cache layer {index} storage does not match model or batch")
        # Some versions preserve dynamic-cache length after reset; check it.
        if int(cache.get_seq_length(index)) != 0:
            raise ValueError(f"initial cache layer {index} is nonempty")
        if type(cache) is StaticCache and (
            torch.count_nonzero(keys).item() or torch.count_nonzero(values).item()
        ):
            raise ValueError(f"initial cache layer {index} contains prior state")
