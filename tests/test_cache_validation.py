"""Regression checks for the release ledger's empty initial-cache contract."""

import copy

import pytest
import torch
from transformers import DynamicCache, StaticCache

from torch_compile_guardrails.serve import generate_fixed_batch, generate_with_commit_buffer

from .test_commit_buffer import _guarded_model


def _generate(model, cache, released, batch=False):
    prompt = torch.tensor([[1, 7, 9], [1, 8, 9]] if batch else [[1, 7, 9]])
    kwargs = dict(max_new_tokens=2, threshold=1.0, initial_cache=cache)
    if batch:
        return generate_fixed_batch(
            model,
            prompt,
            request_ids=["a", "b"],
            on_release=lambda *args: released.append(args),
            **kwargs,
            unsafe_allow_unverified=True,
        )
    return generate_with_commit_buffer(
        model, prompt, on_release=released.append, **kwargs, unsafe_allow_unverified=True
    )


@pytest.mark.parametrize("batch", [False, True])
def test_static_cache_rejects_previous_request_and_reset_matches_fresh(batch):
    model = _guarded_model()
    config = model.causal_lm.config
    cache = StaticCache(config=config, max_cache_len=8)
    first = _generate(model, cache, [], batch)
    released = []
    with pytest.raises(ValueError, match="nonempty|prior state"):
        _generate(model, cache, released, batch)
    assert released == []
    cache.reset()
    after_reset = _generate(model, cache, [], batch)
    fresh = _generate(model, StaticCache(config=config, max_cache_len=8), [], batch)
    if batch:
        assert [r.released_token_ids for r in after_reset] == [r.released_token_ids for r in fresh]
        assert [r.released_token_ids for r in first] == [r.released_token_ids for r in fresh]
    else:
        assert (
            after_reset.released_token_ids == fresh.released_token_ids == first.released_token_ids
        )
        torch.testing.assert_close(
            torch.tensor([t.score for t in after_reset.verified_tokens]),
            torch.tensor([t.score for t in fresh.verified_tokens]),
        )


def test_static_cache_detects_nonzero_value_outside_length_probe():
    model = _guarded_model()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    _generate(model, cache, [])
    cache.reset()
    cache.layers[0].values[0, -1, 0, 0] = 1
    assert int(cache.get_seq_length()) == 0
    with pytest.raises(ValueError, match="prior state"):
        _generate(model, cache, [])


def test_dynamic_cache_rejects_prior_state_and_checks_reset_semantics():
    model = _guarded_model()
    cache = DynamicCache(config=model.causal_lm.config)
    _generate(model, cache, [])
    with pytest.raises(ValueError, match="nonempty"):
        _generate(model, cache, [])
    cache.reset()
    if int(cache.get_seq_length()) == 0:
        after_reset = _generate(model, cache, [])
        fresh = _generate(model, DynamicCache(config=model.causal_lm.config), [])
        assert after_reset.released_token_ids == fresh.released_token_ids
    else:
        with pytest.raises(ValueError, match="nonempty"):
            _generate(model, cache, [])


def test_insufficient_capacity_fails_before_release():
    model = _guarded_model()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=4)
    released = []
    with pytest.raises(ValueError, match="capacity"):
        _generate(model, cache, released)
    assert released == []


def test_cache_with_only_prior_prompt_fails_before_inference():
    model = _guarded_model()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    model.forward_with_cache(torch.tensor([[1, 7, 9]]), None, cache)
    released = []
    with pytest.raises(ValueError, match="nonempty|prior state"):
        _generate(model, cache, released)
    assert released == []


def test_cache_with_other_layer_configuration_is_rejected():
    model = _guarded_model()
    wrong = copy.deepcopy(model.causal_lm.config)
    wrong.num_hidden_layers += 1
    wrong.layer_types.append("full_attention")
    cache = StaticCache(config=wrong, max_cache_len=8)
    with pytest.raises(ValueError, match="layer count"):
        _generate(model, cache, [])


@pytest.mark.parametrize("mismatch", ["device", "dtype"])
def test_initialized_cache_device_and_dtype_mismatch_are_rejected(mismatch):
    model = _guarded_model()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    _generate(model, cache, [])
    cache.reset()
    layer = cache.layers[0]
    if mismatch == "device":
        layer.keys = torch.empty_like(layer.keys, device="meta")
        layer.values = torch.empty_like(layer.values, device="meta")
    else:
        layer.keys = layer.keys.double()
        layer.values = layer.values.double()
    with pytest.raises(ValueError, match=mismatch):
        _generate(model, cache, [])


def test_wrong_initialized_batch_fails_before_release():
    model = _guarded_model()
    cache = StaticCache(config=model.causal_lm.config, max_cache_len=8)
    _generate(model, cache, [], batch=True)
    cache.reset()
    with pytest.raises(ValueError, match="batch"):
        _generate(model, cache, [])
