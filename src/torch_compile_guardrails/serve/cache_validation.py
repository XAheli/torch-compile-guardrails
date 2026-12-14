"""Validate the empty-cache contract of the reference generation APIs."""

from __future__ import annotations

import torch
from transformers.cache_utils import (
    Cache,
    DynamicCache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    StaticCache,
    StaticLayer,
    StaticSlidingWindowLayer,
    get_layer_types_and_kwargs,
)


def _read_counter(value, *, name: str, index: int) -> int:
    if type(value) is int:
        return value
    if (
        isinstance(value, torch.Tensor)
        and value.numel() == 1
        and value.dtype
        in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        )
    ):
        try:
            return int(value.item())
        except (RuntimeError, ValueError, TypeError):
            pass
    raise ValueError(f"initial cache layer {index} has invalid {name}")


def validate_initial_cache(
    cache: Cache | None, model, prompt_ids: torch.Tensor, max_new_tokens: int
) -> None:
    """Reject prior state and incompatible initialized storage before prefill.

    Only ordinary, non-offloaded full and sliding attention caches are
    supported. Static sliding caches store only their effective capacity, so
    an abbreviated cache cannot attest the original window configuration.
    This is a one-time, synchronizing reference check; uninitialized caches
    cannot prove their future device, dtype, or head configuration.
    """
    if cache is None:
        return
    if type(cache) not in (StaticCache, DynamicCache) or getattr(cache, "offloading", False):
        raise ValueError("initial cache must be a non-offloaded StaticCache or DynamicCache")
    config = model.causal_lm.config
    layers = cache.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("initial cache layer count does not match model configuration")
    layer_types, layer_kwargs = get_layer_types_and_kwargs(config.get_text_config(decoder=True))
    if len(layer_types) != len(layers) or len(layer_kwargs) != len(layers):
        raise ValueError("model cache layer configuration does not match its layer count")
    parameter = next(model.causal_lm.parameters())
    if prompt_ids.device != parameter.device:
        raise ValueError("prompt device does not match the model")
    required = prompt_ids.shape[1] + max_new_tokens
    for index, (layer, layer_type, kwargs) in enumerate(
        zip(layers, layer_types, layer_kwargs, strict=True)
    ):
        if layer_type not in ("full_attention", "sliding_attention"):
            raise ValueError(f"initial cache layer {index} uses unsupported attention type")
        sliding = layer_type == "sliding_attention"
        expected_type = (
            (StaticSlidingWindowLayer if sliding else StaticLayer)
            if type(cache) is StaticCache
            else (DynamicSlidingWindowLayer if sliding else DynamicLayer)
        )
        if type(layer) is not expected_type:
            raise ValueError(f"initial cache layer {index} type does not match model configuration")

        window = kwargs.get("sliding_window") if sliding else None
        if sliding and (type(window) is not int or window < 2):
            raise ValueError(f"model sliding window for layer {index} must be at least 2")
        if type(cache) is StaticCache:
            capacity = layer.max_cache_len
            if type(capacity) is not int or capacity <= 0:
                raise ValueError(f"initial cache layer {index} has invalid capacity")
            minimum = min(window, required) if sliding else required
            if capacity < minimum:
                raise ValueError(
                    f"initial cache layer {index} capacity {capacity} is smaller than required {minimum}"
                )
            if sliding and capacity > window:
                raise ValueError(
                    f"initial cache layer {index} capacity exceeds model sliding window"
                )
        elif sliding:
            if layer.sliding_window != window:
                raise ValueError(f"initial cache layer {index} sliding window does not match model")
            if layer.record_past:
                raise ValueError(f"initial cache layer {index} uses unsupported past recording")
            window_tensor = getattr(layer, "_sliding_window_tensor", None)
            if (
                not isinstance(window_tensor, torch.Tensor)
                or _read_counter(window_tensor, name="sliding window metadata", index=index)
                != window
            ):
                raise ValueError(
                    f"initial cache layer {index} sliding window metadata does not match"
                )

        # Check both length representations: some sliding cache implementations
        # keep a Python counter in addition to the tensor counter.
        if _read_counter(layer.get_seq_length(), name="sequence length", index=index) != 0:
            raise ValueError(f"initial cache layer {index} is nonempty")
        for name in ("cumulative_length", "cumulative_length_int"):
            value = getattr(layer, name, 0)
            if _read_counter(value, name=name, index=index) != 0:
                raise ValueError(f"initial cache layer {index} has nonempty {name}")
        if not getattr(layer, "is_initialized", False):
            if layer.keys is not None or layer.values is not None:
                raise ValueError(f"initial cache layer {index} has uninitialized prior state")
            continue
        keys, values = layer.keys, layer.values
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise ValueError(f"initial cache layer {index} has unsupported storage")
        if keys.device != parameter.device or values.device != parameter.device:
            raise ValueError(f"initial cache layer {index} device does not match model")
        if keys.dtype != parameter.dtype or values.dtype != parameter.dtype:
            raise ValueError(f"initial cache layer {index} dtype does not match model")
        if layer.device != parameter.device or layer.dtype != parameter.dtype:
            raise ValueError(f"initial cache layer {index} storage metadata does not match model")
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        expected_prefix = (prompt_ids.shape[0], config.num_key_value_heads)
        if (
            keys.ndim != 4
            or values.shape != keys.shape
            or keys.shape[:2] != expected_prefix
            or keys.shape[-1] != head_dim
            or (type(cache) is StaticCache and keys.shape[-2] != capacity)
        ):
            raise ValueError(f"initial cache layer {index} storage does not match model or batch")
        if type(cache) is StaticCache and (
            torch.count_nonzero(keys).item() or torch.count_nonzero(values).item()
        ):
            raise ValueError(f"initial cache layer {index} contains prior state")
