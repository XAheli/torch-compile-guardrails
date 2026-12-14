"""Cache validation and sliding-window release regressions."""

import copy

import pytest
import torch
from transformers import (
    DynamicCache,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    StaticCache,
)

from torch_compile_guardrails.models.causal_lm import GuardedCausalLM
from torch_compile_guardrails.serve import generate_with_commit_buffer
from torch_compile_guardrails.serve.cache_validation import validate_initial_cache


def mistral(window=4):
    torch.manual_seed(19)
    config = MistralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        sliding_window=window,
    )
    model = MistralForCausalLM(config).eval()
    return GuardedCausalLM(model, score_layer=0).eval()


def hybrid():
    torch.manual_seed(20)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        sliding_window=4,
        use_sliding_window=True,
        layer_types=["full_attention", "sliding_attention"],
    )
    return GuardedCausalLM(Qwen2ForCausalLM(config).eval(), score_layer=0).eval()


def generate(model, cache):
    return generate_with_commit_buffer(
        model,
        torch.tensor([[1, 2, 3, 4, 5, 6]]),
        max_new_tokens=6,
        threshold=1.0,
        initial_cache=cache,
        unsafe_allow_unverified=True,
    )


@pytest.mark.parametrize("cache_type", [StaticCache, DynamicCache])
def test_mistral_release_past_window_and_reset_matches_fresh(cache_type):
    model = mistral()
    config = model.causal_lm.config
    make = lambda: (  # noqa: E731
        StaticCache(config=config, max_cache_len=12)
        if cache_type is StaticCache
        else DynamicCache(config=config)
    )
    cache = make()
    if cache_type is StaticCache:
        assert [layer.max_cache_len for layer in cache.layers] == [4, 4]
    first = generate(model, cache)
    assert len(first.released_token_ids) == 6
    assert all(
        v.absolute_position == v.score_covers_through_position for v in first.verified_tokens
    )
    with pytest.raises(ValueError, match="nonempty|prior state"):
        generate(model, cache)
    cache.reset()
    after_reset = generate(model, cache)
    fresh = generate(model, make())
    assert first.released_token_ids == after_reset.released_token_ids == fresh.released_token_ids
    torch.testing.assert_close(
        torch.tensor([v.score for v in after_reset.verified_tokens]),
        torch.tensor([v.score for v in fresh.verified_tokens]),
    )


def test_static_and_dynamic_mistral_match_full_prefix_across_window():
    model = mistral()
    config = model.causal_lm.config
    prompt = torch.tensor([[1, 2, 3]])
    continuation = [4, 5, 6, 7, 8]
    caches = [StaticCache(config=config, max_cache_len=8), DynamicCache(config=config)]
    for cache in caches:
        validate_initial_cache(cache, model, prompt, len(continuation))
        model.forward_with_cache(prompt, None, cache)
    prefix = prompt
    for token in continuation:
        next_token = torch.tensor([[token]])
        prefix = torch.cat((prefix, next_token), dim=1)
        reference_logits, reference_score = model(prefix)
        for cache in caches:
            logits, score, _ = model.forward_with_cache(next_token, None, cache)
            torch.testing.assert_close(logits, reference_logits, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(score, reference_score, rtol=1e-4, atol=1e-5)


def test_compiled_mistral_decode_releases_across_window():
    model = mistral()
    prompt = torch.tensor([[1, 2, 3]])
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    compiled = torch.compile(model.forward_with_cache, fullgraph=True, backend="eager")
    result = generate_with_commit_buffer(
        model,
        prompt,
        max_new_tokens=5,
        threshold=1.0,
        initial_cache=cache,
        cached_forward=compiled,
        unsafe_allow_unverified=True,
    )
    assert len(result.released_token_ids) == 5
    assert result.stop_reason == "length"
    assert [v.absolute_position for v in result.verified_tokens] == [3, 4, 5, 6, 7]


@pytest.mark.parametrize("cache_type", [StaticCache, DynamicCache])
def test_mistral_blocks_before_release_after_long_prefill(cache_type):
    model = mistral()
    config = model.causal_lm.config
    cache = (
        StaticCache(config=config, max_cache_len=12)
        if cache_type is StaticCache
        else DynamicCache(config=config)
    )
    released = []
    result = generate_with_commit_buffer(
        model,
        torch.tensor([[1, 2, 3, 4, 5, 6]]),
        max_new_tokens=6,
        threshold=0.0,
        initial_cache=cache,
        on_release=released.append,
        unsafe_allow_unverified=True,
    )
    assert result.stop_reason == "block"
    assert result.released_token_ids == []
    assert released == []


def test_hybrid_cache_uses_per_layer_capacity():
    model = hybrid()
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]])
    config = model.causal_lm.config
    cache = StaticCache(config=config, max_cache_len=12)
    assert [layer.max_cache_len for layer in cache.layers] == [12, 4]
    validate_initial_cache(cache, model, prompt, 6)
    small = StaticCache(config=config, max_cache_len=11)
    with pytest.raises(ValueError, match="capacity"):
        validate_initial_cache(small, model, prompt, 6)
    cache.layers.reverse()
    with pytest.raises(ValueError, match="type does not match"):
        validate_initial_cache(cache, model, prompt, 6)


@pytest.mark.parametrize("cache_type", [StaticCache, DynamicCache])
@pytest.mark.parametrize("actual_window", [None, 3, 5])
def test_wrong_sliding_configuration_fails_before_release(cache_type, actual_window):
    model = mistral()
    wrong_config = copy.deepcopy(model.causal_lm.config)
    wrong_config.sliding_window = actual_window
    cache = (
        StaticCache(config=wrong_config, max_cache_len=12)
        if cache_type is StaticCache
        else DynamicCache(config=wrong_config)
    )
    released = []
    with pytest.raises(ValueError, match="type does not match|capacity|sliding window"):
        generate_with_commit_buffer(
            model,
            torch.tensor([[1, 2, 3, 4, 5, 6]]),
            max_new_tokens=6,
            threshold=1.0,
            initial_cache=cache,
            on_release=released.append,
            unsafe_allow_unverified=True,
        )
    assert not released


def test_short_sliding_capacity_can_serve_a_short_request():
    model = mistral(window=8)
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=4)
    prompt = torch.tensor([[1, 2]])
    result = generate_with_commit_buffer(
        model,
        prompt,
        max_new_tokens=2,
        threshold=1.0,
        initial_cache=cache,
        unsafe_allow_unverified=True,
    )
    assert len(result.released_token_ids) == 2


@pytest.mark.parametrize("counter", ["cumulative_length", "cumulative_length_int"])
def test_stale_sliding_counters_are_rejected(counter):
    model = mistral()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=12)
    generate(model, cache)
    cache.reset()
    value = getattr(cache.layers[0], counter)
    if isinstance(value, torch.Tensor):
        value.fill_(1)
    else:
        setattr(cache.layers[0], counter, 1)
    with pytest.raises(ValueError, match="nonempty"):
        generate(model, cache)


def test_dynamic_sliding_past_recording_is_rejected():
    model = mistral()
    cache = DynamicCache(config=model.causal_lm.config)
    cache.layers[0].activate_past_recording()
    with pytest.raises(ValueError, match="past recording"):
        generate(model, cache)
