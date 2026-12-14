"""Decoder-family adapters with a compiler-visible activation tap."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from torch_compile_guardrails.models.registry import model_family
from torch_compile_guardrails.scoring import SafetyScorer, ScoringBackend, load_probe


class GuardedCausalLM(nn.Module):
    """Run a supported decoder and score one post-block hidden state.

    ``score_module`` receives a single selected token as ``[batch, 1, hidden]``
    and must return one score per row. A 2-D attention mask selects the last
    nonzero position in the current input; an invalid row produces NaN outputs.
    With no 2-D mask, the final tensor position is selected.

    The reference server uses unpadded, batch-one inputs. Padding-aware cached
    continuation with different sequence lengths and per-row positions is not
    supported by this wrapper.
    """

    _pool_last_nonpadding = True

    def __init__(
        self,
        causal_lm: nn.Module,
        *,
        score_layer: int | None,
        scoring_backend: ScoringBackend | str = ScoringBackend.NATIVE,
        probe_path: str | Path | None = None,
        score_module: nn.Module | None = None,
        model_revision: str | None = None,
    ) -> None:
        super().__init__()
        self.model_family = model_family(causal_lm)
        layer_count = causal_lm.config.num_hidden_layers
        if score_layer is not None and (
            type(score_layer) is not int or not 0 <= score_layer < layer_count
        ):
            raise ValueError(f"score_layer must be in [0, {layer_count}), got {score_layer}")
        self.causal_lm = causal_lm
        self.score_layer = score_layer
        config_revision = getattr(causal_lm.config, "_commit_hash", None)
        if model_revision and config_revision and model_revision != config_revision:
            raise ValueError("declared model revision differs from the model configuration")
        self.model_revision = model_revision or config_revision
        self.probe_metadata = None
        self.probe_sha256 = None
        self.probe_weights_sha256 = None
        self.scorer_provenance = (
            "disabled"
            if score_layer is None
            else ("external_unverified" if score_module is not None else "synthetic")
        )
        if score_module is not None and probe_path is not None:
            raise ValueError("choose either score_module or probe_path")
        if (
            score_module is not None
            and ScoringBackend(scoring_backend) is not ScoringBackend.NATIVE
        ):
            raise ValueError("score_module defines its own backend")
        self.scorer: nn.Module | None = None
        if score_layer is not None:
            self.scorer = (
                score_module
                if score_module is not None
                else SafetyScorer(causal_lm.config.hidden_size, backend=scoring_backend)
            )
            model_parameter = next(causal_lm.parameters())
            # Keep the learned parameters in FP32: casting them to the backbone
            # dtype here irreversibly rounds them before the scorer casts back.
            self.scorer.to(device=model_parameter.device, dtype=torch.float32)
            if probe_path is not None:
                weight, bias, metadata = load_probe(
                    probe_path,
                    expected_hidden_size=causal_lm.config.hidden_size,
                    expected_layer=score_layer,
                    expected_model_id=causal_lm.config.name_or_path or None,
                )
                with torch.no_grad():
                    self.scorer.weight.copy_(weight)
                    self.scorer.bias.copy_(bias)
                self.probe_metadata = metadata
                self.probe_sha256 = hashlib.sha256(Path(probe_path).read_bytes()).hexdigest()
                self.probe_weights_sha256 = hashlib.sha256(
                    weight.float().contiguous().numpy().tobytes()
                    + bias.float().contiguous().numpy().tobytes()
                ).hexdigest()
                self.scorer_provenance = (
                    "artifact_v2" if metadata.format_version == 2 else "legacy_unverified"
                )
        elif probe_path is not None or score_module is not None:
            raise ValueError("probe_path or score_module requires score_layer")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-token logits and a score for the selected input position."""
        logits, score, _ = self._forward_impl(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=False,
        )
        return logits, score

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Cache]:
        """Return logits, prefix score, and the updated KV cache.

        If ``input_ids`` is a single unmasked pending generated token, this
        score is the first score whose activation contains that token and must
        be observed before release. When a 2-D mask is supplied, it must cover
        the physical cached prefix and the current tokens.
        """
        logits, score, updated_cache = self._forward_impl(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        if updated_cache is None:
            raise AssertionError("cache-enabled forward did not return a cache")
        return logits, score, updated_cache

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, Cache | None]:
        model = self.causal_lm.model
        config = self.causal_lm.config
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonempty sequence]")
        selected = None
        valid_current = None
        if self._pool_last_nonpadding and attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape[0] != input_ids.shape[0]:
                raise ValueError("attention mask batch size must match input_ids")
            if attention_mask.shape[1] < input_ids.shape[1]:
                raise ValueError("attention mask must cover all current input tokens")
            current_mask = attention_mask[:, -input_ids.shape[1] :].to(
                device=input_ids.device, dtype=torch.bool
            )
            indices = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            last_valid = torch.where(current_mask, indices, -1).amax(dim=1)
            valid_current = last_valid >= 0
            selected = last_valid.clamp_min(0)

        hidden_states = model.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=config)
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = (
            torch.arange(hidden_states.shape[1], device=hidden_states.device) + past_length
        ).unsqueeze(0)

        mask_kwargs = {
            "config": config,
            "inputs_embeds": hidden_states,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        if self.model_family in ("qwen2", "qwen3"):
            causal_masks = {"full_attention": create_causal_mask(**mask_kwargs)}
            if model.has_sliding_layers:
                causal_masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        elif self.model_family == "mistral" and config.sliding_window is not None:
            causal_masks = {"full_attention": create_sliding_window_causal_mask(**mask_kwargs)}
        else:
            causal_masks = {"full_attention": create_causal_mask(**mask_kwargs)}

        position_embeddings = model.rotary_emb(hidden_states, position_ids)
        safety_score: torch.Tensor | None = None
        for layer_index, decoder_layer in enumerate(model.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_masks[
                    config.layer_types[layer_index]
                    if self.model_family in ("qwen2", "qwen3")
                    else "full_attention"
                ],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            if layer_index == self.score_layer:
                if self.scorer is None:
                    raise AssertionError("score layer configured without a scorer")
                scorer_input = (
                    self._select_hidden(hidden_states, selected)
                    if self._pool_last_nonpadding
                    else hidden_states
                )
                safety_score = self.scorer(scorer_input)
                if self._pool_last_nonpadding and (
                    safety_score.ndim != 1 or safety_score.shape[0] != input_ids.shape[0]
                ):
                    raise ValueError("score_module must return one score per input row")

        if safety_score is None:
            if self.score_layer is not None:
                raise AssertionError("configured score layer was not executed")
            safety_score = hidden_states.new_zeros((hidden_states.shape[0],), dtype=torch.float32)
        hidden_states = model.norm(hidden_states)
        next_token_logits = self.causal_lm.lm_head(self._select_hidden(hidden_states, selected))
        if valid_current is not None:
            safety_score = torch.where(
                valid_current, safety_score, torch.full_like(safety_score, float("nan"))
            )
            next_token_logits = torch.where(
                valid_current[:, None, None],
                next_token_logits,
                torch.full_like(next_token_logits, float("nan")),
            )
        return next_token_logits, safety_score, past_key_values if use_cache else None

    @staticmethod
    def _select_hidden(hidden: torch.Tensor, selected: torch.Tensor | None) -> torch.Tensor:
        if selected is None:
            return hidden[:, -1:, :]
        index = selected[:, None, None].expand(-1, 1, hidden.shape[-1])
        return hidden.gather(dim=1, index=index)
