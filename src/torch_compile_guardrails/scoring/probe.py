"""Versioned linear-probe artifacts tied to one model checkpoint and layer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class ProbeMetadata:
    model_id: str
    score_layer: int
    hidden_size: int
    dataset: str
    pooling: str = "last_token"
    format_version: int = 1
    model_revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    chat_template_sha256: str | None = None
    enable_thinking: bool | None = None
    tap_semantics: str | None = None
    normalization: str | None = None
    score_dtype: str | None = None
    score_domain: str | None = None
    label_semantics: str | None = None
    training_manifest_sha256: str | None = None

    def validate(self) -> None:
        if self.format_version not in (1, 2):
            raise ValueError(f"unsupported probe format version: {self.format_version}")
        if self.hidden_size <= 0 or self.score_layer < 0 or not self.dataset:
            raise ValueError("invalid probe dimensions, layer, or dataset")
        if self.pooling != "last_token":
            raise ValueError("unsupported probe pooling")
        if self.format_version == 1:
            if any(
                value is not None
                for value in (
                    self.model_revision,
                    self.tokenizer_id,
                    self.tokenizer_revision,
                    self.chat_template_sha256,
                    self.enable_thinking,
                    self.tap_semantics,
                    self.normalization,
                    self.score_dtype,
                    self.score_domain,
                    self.label_semantics,
                    self.training_manifest_sha256,
                )
            ):
                raise ValueError("version 1 probes cannot carry version 2 provenance fields")
            return  # Legacy files do not establish training or execution provenance.
        strings = (
            self.model_id,
            self.model_revision,
            self.tokenizer_id,
            self.tokenizer_revision,
            self.label_semantics,
        )
        if any(not isinstance(value, str) or not value for value in strings):
            raise ValueError(
                "version 2 probe requires model, tokenizer, revisions and label semantics"
            )
        if any(
            not re.fullmatch(r"[0-9a-f]{40}", value)
            for value in (self.model_revision, self.tokenizer_revision)
        ):
            raise ValueError("version 2 probe revisions must be immutable 40-character commits")
        if not isinstance(self.enable_thinking, bool):
            raise ValueError("version 2 probe requires the thinking/template setting")
        for value in (self.chat_template_sha256, self.training_manifest_sha256):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("version 2 probe requires valid provenance SHA-256 hashes")
        if (self.tap_semantics, self.normalization, self.score_dtype, self.score_domain) != (
            "post_decoder_block",
            "none",
            "float32",
            "sigmoid_probability",
        ):
            raise ValueError("version 2 probe execution semantics are unsupported")


def save_probe(
    path: str | Path,
    weight: torch.Tensor,
    bias: torch.Tensor,
    metadata: ProbeMetadata,
) -> None:
    metadata.validate()
    if weight.shape != (metadata.hidden_size,) or bias.shape != ():
        raise ValueError("probe tensor shapes do not match metadata")
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError("probe parameters must be finite")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_dict = asdict(metadata)
    if metadata.format_version == 1:
        metadata_dict = {
            key: metadata_dict[key]
            for key in (
                "model_id",
                "score_layer",
                "hidden_size",
                "dataset",
                "pooling",
                "format_version",
            )
        }
    torch.save(
        {
            "weight": weight.detach().float().cpu(),
            "bias": bias.detach().float().cpu(),
            "metadata": metadata_dict,
        },
        path,
    )


def load_probe(
    path: str | Path,
    *,
    expected_hidden_size: int,
    expected_layer: int,
    expected_model_id: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ProbeMetadata]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"weight", "bias", "metadata"} <= payload.keys():
        raise ValueError("invalid probe artifact")
    try:
        metadata = ProbeMetadata(**payload["metadata"])
    except (TypeError, KeyError) as error:
        raise ValueError("invalid probe metadata") from error
    metadata.validate()
    if metadata.hidden_size != expected_hidden_size:
        raise ValueError(
            f"probe hidden size {metadata.hidden_size} does not match model {expected_hidden_size}"
        )
    if metadata.score_layer != expected_layer:
        raise ValueError(
            f"probe layer {metadata.score_layer} does not match configured layer {expected_layer}"
        )
    if expected_model_id is not None and metadata.model_id != expected_model_id:
        raise ValueError(f"probe model {metadata.model_id!r} does not match {expected_model_id!r}")
    weight = payload["weight"]
    bias = payload["bias"]
    if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise ValueError("probe weight and bias must be tensors")
    if weight.shape != (expected_hidden_size,) or bias.shape != ():
        raise ValueError("probe tensor shapes do not match metadata")
    if not weight.is_floating_point() or not bias.is_floating_point():
        raise ValueError("probe parameters must be floating point")
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError("probe parameters must be finite")
    return weight, bias, metadata
