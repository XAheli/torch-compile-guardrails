"""Validate the experimental raw-state response probe configuration."""


def validate_response_probe_config(config: dict, *, model_id: str, model_revision: str) -> None:
    """Reject a head whose checkpoint metadata does not match this adapter."""
    expected = {
        "model_id": model_id,
        "model_revision": model_revision,
        "model_type": "guardrails_raw_mlp",
        "hf_post_block_layer": 20,
        "base_model_layer_ids": [21],
        "labels": ["label_8"],
        "hidden_size": 4096,
        "intermediate_size": 64,
        "hidden_act": "gelu",
    }
    if (
        model_id != "Qwen/Qwen3-8B"
        or model_revision != "b968826d9c46dd6066d109eabc6255188de91218"
        or any(config.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("response head does not match the pinned backbone and tap")
