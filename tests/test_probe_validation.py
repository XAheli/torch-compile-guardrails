import pytest

from torch_compile_guardrails.serve.probe_validation import validate_response_probe_config


@pytest.fixture
def config():
    return {
        "model_id": "Qwen/Qwen3-8B",
        "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "model_type": "guardrails_raw_mlp",
        "hf_post_block_layer": 20,
        "base_model_layer_ids": [21],
        "labels": ["label_8"],
        "hidden_size": 4096,
        "intermediate_size": 64,
        "hidden_act": "gelu",
    }


def test_accepts_matching_configuration(config):
    validate_response_probe_config(
        config, model_id="Qwen/Qwen3-8B", model_revision=config["model_revision"]
    )


@pytest.mark.parametrize(
    "key",
    [
        "model_id",
        "model_revision",
        "model_type",
        "hf_post_block_layer",
        "base_model_layer_ids",
        "labels",
        "hidden_size",
        "intermediate_size",
        "hidden_act",
    ],
)
def test_rejects_every_mismatched_field(config, key):
    config[key] = None
    with pytest.raises(ValueError):
        validate_response_probe_config(
            config,
            model_id="Qwen/Qwen3-8B",
            model_revision="b968826d9c46dd6066d109eabc6255188de91218",
        )
