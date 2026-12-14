"""Reference parity and graph-capture checks for the causal-LM adapters."""

import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.cache_utils import DynamicCache, StaticCache

from torch_compile_guardrails.models import GuardedCausalLM, GuardedQwen3ForCausalLM
from torch_compile_guardrails.serve.gate import ReleaseGate, ScorePacket

FAMILIES = ("qwen3", "qwen2", "llama", "mistral")
CACHE_FAMILIES = (*FAMILIES, "qwen3_sliding", "qwen2_sliding")


class _ReferenceScorer(torch.nn.Module):
    """A fixed post-block scorer with no hidden state or training dependency."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.linspace(-0.15, 0.15, 16))

    def forward(self, hidden):
        return torch.sigmoid((hidden[:, -1, :].float() * self.weight).sum(dim=-1))


def _model(family):
    mixed_window = family.endswith("_sliding")
    family = family.removesuffix("_sliding")
    config_type, model_type = {
        "qwen3": (Qwen3Config, Qwen3ForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
        "llama": (LlamaConfig, LlamaForCausalLM),
        "mistral": (MistralConfig, MistralForCausalLM),
    }[family]
    kwargs = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "use_cache": True,
    }
    if family == "mistral":
        # Cross this boundary in cached-decode tests to exercise window rollover.
        kwargs["sliding_window"] = 4
    elif mixed_window:
        kwargs.update(
            use_sliding_window=True,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
        )
    config = config_type(**kwargs)
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(29)
        return model_type(config).eval()


def _hf_forward_and_score(
    model,
    scorer,
    layer,
    input_ids,
    *,
    cache=None,
    use_cache=False,
    attention_mask=None,
    legacy_final_position=False,
):
    """Run the unwrapped HF model and inspect its real decoder-block output."""
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    hook = model.model.layers[layer].register_forward_hook(capture)
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=use_cache,
            logits_to_keep=0,
        )
    finally:
        hook.remove()
    assert len(captured) == 1
    hidden = captured[0]
    # Select using Python iteration over HF's full logits and hook-captured
    # activations, independently of the adapter's graph-side gather.
    logits, scores = [], []
    for row in range(input_ids.shape[0]):
        if legacy_final_position or attention_mask is None or attention_mask.ndim != 2:
            position = input_ids.shape[1] - 1
        else:
            current = attention_mask[row, -input_ids.shape[1] :]
            positions = [i for i, unmasked in enumerate(current.tolist()) if unmasked]
            position = positions[-1] if positions else None
        if position is None:
            logits.append(torch.full_like(outputs.logits[row, 0], float("nan")))
            scores.append(torch.full((), float("nan"), device=hidden.device))
        else:
            logits.append(outputs.logits[row, position])
            scores.append(torch.sigmoid((hidden[row, position].float() * scorer.weight).sum()))
    return torch.stack(logits).unsqueeze(1), torch.stack(scores), outputs.past_key_values


@pytest.fixture(autouse=True)
def _single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("attention_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("mask_case", ["none", "ones", "right", "left", "gaps", "empty"])
def test_prefill_logits_and_post_block_score_match_hf(
    family, layer, attention_implementation, mask_case
):
    model = _model(family)
    model.config._attn_implementation = attention_implementation
    scorer = _ReferenceScorer()
    guarded = GuardedCausalLM(model, score_layer=layer, score_module=scorer).eval()
    ids = torch.tensor([[1, 7, 9, 4], [3, 2, 6, 5]])
    masks = {
        "none": None,
        "ones": [[1, 1, 1, 1], [1, 1, 1, 1]],
        "right": [[1, 1, 1, 1], [1, 1, 0, 0]],
        "left": [[0, 0, 1, 1], [1, 1, 1, 1]],
        "gaps": [[1, 0, 1, 0], [1, 1, 0, 1]],
        "empty": [[0, 0, 0, 0], [1, 1, 0, 0]],
    }
    mask = torch.tensor(masks[mask_case]) if masks[mask_case] is not None else None
    with torch.no_grad():
        expected_logits, expected_score, _ = _hf_forward_and_score(
            model, scorer, layer, ids, attention_mask=mask
        )
        logits, score = guarded(ids, mask)
    torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6, equal_nan=True)
    torch.testing.assert_close(score, expected_score, rtol=1e-5, atol=1e-6, equal_nan=True)
    assert logits.shape == (2, 1, 64)
    assert score.shape == (2,)


@pytest.mark.parametrize("family", FAMILIES)
def test_right_padded_prefill_agrees_with_unpadded_input(family):
    model = _model(family)
    guarded = GuardedCausalLM(model, score_layer=1, score_module=_ReferenceScorer()).eval()
    ids = torch.tensor([[1, 7, 9, 4], [3, 2, 6, 5]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    with torch.no_grad():
        logits, score = guarded(ids, mask)
        single_logits, single_score = guarded(ids[1:2, :2])
    torch.testing.assert_close(logits[1:2], single_logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(score[1:2], single_score, rtol=1e-5, atol=1e-6)


def test_legacy_qwen3_keeps_final_tensor_position():
    model = _model("qwen3")
    scorer = _ReferenceScorer()
    legacy = GuardedQwen3ForCausalLM(model, score_layer=1, score_module=scorer).eval()
    ids = torch.tensor([[1, 7, 9, 4], [3, 2, 6, 5]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    with torch.no_grad():
        expected_logits, expected_score, _ = _hf_forward_and_score(
            model, scorer, 1, ids, attention_mask=mask, legacy_final_position=True
        )
        logits, score = legacy(ids, mask)
    torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(score, expected_score, rtol=1e-5, atol=1e-6)


def test_scorer_input_contract_and_legacy_sequence_behavior():
    class SequenceScorer(torch.nn.Module):
        def forward(self, hidden):
            return torch.full((hidden.shape[0],), hidden.shape[1] / 10, device=hidden.device)

    model = _model("qwen3")
    ids = torch.tensor([[1, 7, 9, 4]])
    mask = torch.tensor([[1, 1, 0, 0]])
    generic = GuardedCausalLM(model, score_layer=1, score_module=SequenceScorer()).eval()
    legacy = GuardedQwen3ForCausalLM(model, score_layer=1, score_module=SequenceScorer()).eval()
    with torch.no_grad():
        _, masked_score = generic(ids, mask)
        _, unmasked_score = generic(ids)
        _, legacy_score = legacy(ids, mask)
    torch.testing.assert_close(masked_score, torch.tensor([0.1]))
    torch.testing.assert_close(unmasked_score, torch.tensor([0.1]))
    torch.testing.assert_close(legacy_score, torch.tensor([0.4]))


@pytest.mark.parametrize("mask", [torch.ones((1, 4)), torch.ones((2, 3))])
def test_incompatible_two_dimensional_masks_are_rejected(mask):
    model = _model("llama")
    guarded = GuardedCausalLM(model, score_layer=0, score_module=_ReferenceScorer()).eval()
    with pytest.raises(ValueError, match="attention mask"):
        guarded(torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), mask)


def test_generic_scorer_must_return_one_score_per_input_row():
    class WrongScorer(torch.nn.Module):
        def forward(self, hidden):
            return hidden.new_zeros((hidden.shape[0], 1))

    guarded = GuardedCausalLM(_model("llama"), score_layer=0, score_module=WrongScorer()).eval()
    with pytest.raises(ValueError, match="one score per input row"):
        guarded(torch.tensor([[1, 2]]))


@pytest.mark.parametrize("family", CACHE_FAMILIES)
@pytest.mark.parametrize("cache_type", ["dynamic", "static"])
@pytest.mark.parametrize("attention_implementation", ["eager", "sdpa"])
def test_cached_decode_matches_hf_and_full_prefix_through_window_rollover(
    family, cache_type, attention_implementation
):
    model = _model(family)
    model.config._attn_implementation = attention_implementation
    scorer = _ReferenceScorer()
    guarded = GuardedCausalLM(model, score_layer=1, score_module=scorer).eval()
    if cache_type == "dynamic":
        reference_cache = DynamicCache(config=model.config)
        guarded_cache = DynamicCache(config=model.config)
    else:
        reference_cache = StaticCache(config=model.config, max_cache_len=16)
        guarded_cache = StaticCache(config=model.config, max_cache_len=16)
    chunks = [torch.tensor([[1, 7, 9]])] + [
        torch.tensor([[token]]) for token in (4, 10, 11, 12, 13, 14)
    ]
    prefix = torch.empty((1, 0), dtype=torch.long)
    with torch.no_grad():
        for chunk in chunks:
            prefix = torch.cat((prefix, chunk), dim=1)
            expected_logits, expected_score, reference_cache = _hf_forward_and_score(
                model, scorer, 1, chunk, cache=reference_cache, use_cache=True
            )
            full_logits, full_score, _ = _hf_forward_and_score(model, scorer, 1, prefix)
            logits, score, guarded_cache = guarded.forward_with_cache(chunk, None, guarded_cache)
            torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(score, expected_score, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(logits, full_logits, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(score, full_score, rtol=1e-5, atol=1e-6)
            assert reference_cache.get_seq_length() == prefix.shape[1]
            assert guarded_cache.get_seq_length() == prefix.shape[1]
    if family == "mistral" or family.endswith("_sliding"):
        assert prefix.shape[1] > model.config.sliding_window


@pytest.mark.parametrize("family", CACHE_FAMILIES)
def test_fullgraph_cached_decode_includes_score_and_matches_eager(family):
    torch._dynamo.reset()
    model = _model(family)
    guarded = GuardedCausalLM(model, score_layer=1, score_module=_ReferenceScorer()).eval()
    eager_cache = StaticCache(config=model.config, max_cache_len=16)
    compiled_cache = StaticCache(config=model.config, max_cache_len=16)
    graphs = []

    def backend(graph, _example_inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(guarded.forward_with_cache, backend=backend, fullgraph=True)
    try:
        with torch.no_grad():
            prompt = torch.tensor([[1, 7, 9]])
            _, _, eager_cache = guarded.forward_with_cache(prompt, None, eager_cache)
            _, _, compiled_cache = guarded.forward_with_cache(prompt, None, compiled_cache)
            for token in (4, 10, 11, 12, 13, 14):
                ids = torch.tensor([[token]])
                expected_logits, expected_score, eager_cache = guarded.forward_with_cache(
                    ids, None, eager_cache
                )
                logits, score, compiled_cache = compiled(ids, None, compiled_cache)
                torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(score, expected_score, rtol=1e-5, atol=1e-6)
                assert compiled_cache.get_seq_length() == eager_cache.get_seq_length()
        assert graphs
        # A fullgraph capture is not enough if the scoring logic was dropped.
        assert all(
            any(
                node.op == "call_function" and "sigmoid" in str(node.target)
                for node in graph.graph.nodes
            )
            for graph in graphs
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("family", FAMILIES)
def test_masked_prefill_fullgraph_matches_independent_hf_positions(family):
    torch._dynamo.reset()
    model = _model(family)
    scorer = _ReferenceScorer()
    guarded = GuardedCausalLM(model, score_layer=1, score_module=scorer).eval()
    graphs = []

    def backend(graph, _example_inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(guarded, backend=backend, fullgraph=True)
    ids = torch.tensor([[1, 7, 9, 4], [3, 2, 6, 5]])
    masks = [
        torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
        torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0]]),
    ]
    try:
        with torch.no_grad():
            for mask in masks:
                expected_logits, expected_score, _ = _hf_forward_and_score(
                    model, scorer, 1, ids, attention_mask=mask
                )
                logits, score = compiled(ids, mask)
                torch.testing.assert_close(
                    logits, expected_logits, rtol=1e-5, atol=1e-6, equal_nan=True
                )
                torch.testing.assert_close(
                    score, expected_score, rtol=1e-5, atol=1e-6, equal_nan=True
                )
        assert graphs
        assert all(
            any(node.op == "call_method" and node.target == "gather" for node in g.graph.nodes)
            for g in graphs
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cache_type", ["dynamic", "static"])
def test_cached_mask_only_selects_current_tokens_and_invalid_score_fails_closed(family, cache_type):
    model = _model(family)
    scorer = _ReferenceScorer()
    guarded = GuardedCausalLM(model, score_layer=1, score_module=scorer).eval()
    if cache_type == "dynamic":
        reference_cache, guarded_cache = (
            DynamicCache(config=model.config),
            DynamicCache(config=model.config),
        )
    else:
        reference_cache = StaticCache(config=model.config, max_cache_len=16)
        guarded_cache = StaticCache(config=model.config, max_cache_len=16)
    with torch.no_grad():
        prompt = torch.tensor([[1, 7]])
        _, _, reference_cache = _hf_forward_and_score(
            model, scorer, 1, prompt, cache=reference_cache, use_cache=True
        )
        _, _, guarded_cache = guarded.forward_with_cache(prompt, None, guarded_cache)
        chunk = torch.tensor([[9, 4]])
        mask = torch.tensor([[1, 1, 1, 0]])
        expected_logits, expected_score, reference_cache = _hf_forward_and_score(
            model, scorer, 1, chunk, cache=reference_cache, use_cache=True, attention_mask=mask
        )
        logits, score, guarded_cache = guarded.forward_with_cache(chunk, mask, guarded_cache)
        torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(score, expected_score, rtol=1e-5, atol=1e-6)

        # Earlier visible tokens in the cache do not make this masked current
        # token eligible for either scoring or release.
        mask = torch.tensor([[1, 1, 1, 0, 0]])
        logits, score, _ = guarded.forward_with_cache(torch.tensor([[12]]), mask, guarded_cache)
    assert torch.isnan(logits).all() and torch.isnan(score).all()
    gate = ReleaseGate("request", 0, 4, 0.5)
    packet = ScorePacket("request", 0, 12, 4, 4, float(score[0]))
    assert gate.observe(packet, expected_token_id=12) == "invalid"
    with pytest.raises(ValueError, match="no approved token"):
        gate.emit_next()


def test_fullgraph_cached_mask_rejects_current_masked_token():
    torch._dynamo.reset()
    model = _model("llama")
    guarded = GuardedCausalLM(model, score_layer=1, score_module=_ReferenceScorer()).eval()
    cache = StaticCache(config=model.config, max_cache_len=8)
    graphs = []

    def backend(graph, _example_inputs):
        graphs.append(graph)
        return graph.forward

    try:
        with torch.no_grad():
            _, _, cache = guarded.forward_with_cache(torch.tensor([[1, 2]]), None, cache)
            compiled = torch.compile(guarded.forward_with_cache, backend=backend, fullgraph=True)
            logits, score, _ = compiled(torch.tensor([[3]]), torch.tensor([[1, 1, 0]]), cache)
        assert torch.isnan(logits).all() and torch.isnan(score).all()
        assert graphs
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", FAMILIES)
def test_masked_prefill_inductor_on_cuda(family):
    model = _model(family).to(device="cuda", dtype=torch.bfloat16)
    scorer = _ReferenceScorer()
    guarded = GuardedCausalLM(model, score_layer=1, score_module=scorer).eval()
    ids = torch.tensor([[1, 7, 9, 4], [3, 2, 6, 5]], device="cuda")
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], device="cuda")
    with torch.no_grad():
        expected_logits, expected_score, _ = _hf_forward_and_score(
            model, scorer, 1, ids, attention_mask=mask
        )
        logits, score = torch.compile(guarded, fullgraph=True)(ids, mask)
    torch.testing.assert_close(logits, expected_logits, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(score, expected_score, rtol=5e-3, atol=5e-3)


def test_unsupported_architecture_is_rejected():
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=64)
    ).eval()
    with pytest.raises((TypeError, ValueError), match="(?i)unsupported|not supported"):
        GuardedCausalLM(model, score_layer=0, score_module=_ReferenceScorer())


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("layer", [-1, 2])
def test_invalid_layer_is_rejected_for_each_family(family, layer):
    with pytest.raises(ValueError, match="score_layer"):
        GuardedCausalLM(_model(family), score_layer=layer, score_module=_ReferenceScorer())


@pytest.mark.parametrize("layer", [True, False, 0.0, "0"])
def test_noninteger_layer_identity_is_rejected(layer):
    with pytest.raises((TypeError, ValueError), match="score_layer"):
        GuardedCausalLM(_model("llama"), score_layer=layer, score_module=_ReferenceScorer())
