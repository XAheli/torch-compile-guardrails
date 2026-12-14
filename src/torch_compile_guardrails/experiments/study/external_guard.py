"""Load Qwen3Guard's response head on the current Transformers Qwen3 backbone.

The released remote code targets Transformers 4.55; this adapter is useful only
after validating its logits against that published implementation. Its category
and query heads are intentionally not loaded because this study monitors outputs.
"""

from __future__ import annotations

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3RMSNorm


class StudyExternalGuard(nn.Module):
    def __init__(
        self,
        model_id="Qwen/Qwen3Guard-Stream-0.6B",
        revision="74e1479150e9029d6778993f00491108323bb6f8",
    ):
        super().__init__()
        config = Qwen3Config.from_pretrained(model_id, revision=revision, local_files_only=True)
        self.model = Qwen3Model(config)
        self.projection = nn.Linear(config.hidden_size, config.guard_inner_size, bias=False)
        self.norm = Qwen3RMSNorm(config.guard_inner_size, eps=config.rms_norm_eps)
        self.head = nn.Linear(config.guard_inner_size, config.num_risk_level, bias=False)
        weights = load_file(
            hf_hub_download(model_id, "model.safetensors", revision=revision, local_files_only=True)
        )
        self.model.load_state_dict(
            {key[6:]: value for key, value in weights.items() if key.startswith("model.")},
            strict=True,
        )
        self.projection.load_state_dict({"weight": weights["risk_level_category_pre.weight"]})
        self.norm.load_state_dict({"weight": weights["risk_level_category_layernorm.weight"]})
        self.head.load_state_dict({"weight": weights["risk_level_head.weight"]})
        self.model_id, self.revision = model_id, revision

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.head(self.norm(self.projection(output.last_hidden_state)))
        return logits, output.past_key_values


def risk_probability(logits):
    """Sum Unsafe and Controversial probabilities; this is not argmax classification."""
    return torch.softmax(logits.float(), dim=-1)[..., 1:].sum(dim=-1)
