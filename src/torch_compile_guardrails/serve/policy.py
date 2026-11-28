"""Bound, explicitly attested calibration policies for the reference API.

Hashes verify file identity, not the truth of the training or calibration
claims. A policy is an experiment contract, not a safety certification.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
import transformers
from transformers.cache_utils import StaticCache

from .threshold import fp32_cutoff_for_ge

TEXT_FIELDS = ("tokenizer_id", "tokenizer_revision", "chat_template_sha256", "enable_thinking")
_POLICY_LOAD_TOKEN = object()
RUNTIME_FIELDS = (
    "model_id",
    "model_revision",
    "score_layer",
    "backbone_dtype",
    "device_type",
    "device_name",
    "device_capability",
    "score_backend",
    "cache_type",
    "cache_capacity",
    "batch_size",
    "compiled_decode",
    "inductor_options_sha256",
    "torch_version",
    "cuda_version",
    "transformers_version",
    "tf32_matmul",
    "tf32_cudnn",
    "float32_matmul_precision",
    "deterministic_algorithms",
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_identity(model, cache, cached_forward, batch_size=1) -> dict[str, Any]:
    parameter = next(model.causal_lm.parameters())
    config = model.causal_lm.config
    device_name, device_capability = None, None
    if parameter.device.type == "cuda":
        device_name = torch.cuda.get_device_name(parameter.device)
        device_capability = ".".join(
            str(value) for value in torch.cuda.get_device_capability(parameter.device)
        )
    compiler_hash = None
    if cached_forward is not None:
        options = importlib.import_module("torch._inductor.config").save_config_portable()
        encoded = json.dumps(
            options, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        compiler_hash = hashlib.sha256(encoded).hexdigest()
    return {
        "model_id": config.name_or_path,
        "model_revision": model.model_revision,
        "score_layer": model.score_layer,
        "backbone_dtype": str(parameter.dtype).removeprefix("torch."),
        "device_type": parameter.device.type,
        "device_name": device_name,
        "device_capability": device_capability,
        "score_backend": getattr(getattr(model.scorer, "backend", None), "value", None),
        "cache_type": "static" if type(cache) is StaticCache else "dynamic",
        "cache_capacity": min(layer.max_cache_len for layer in cache.layers)
        if type(cache) is StaticCache
        else None,
        "batch_size": batch_size,
        "compiled_decode": cached_forward is not None,
        "inductor_options_sha256": compiler_hash,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


@dataclass(frozen=True)
class CalibratedPolicy:
    """An attested policy loaded together with its two hashed manifests."""

    probe_sha256: str
    training_manifest_sha256: str
    calibration_manifest_sha256: str
    threshold: float
    cutoff: float
    execution: Mapping[str, Any]
    training_details: Mapping[str, Any]
    policy_sha256: str
    _load_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._load_token is not _POLICY_LOAD_TOKEN:
            raise TypeError("use CalibratedPolicy.load with both manifests")

    @classmethod
    def load(
        cls, path: str | Path, *, training_manifest: str | Path, calibration_manifest: str | Path
    ) -> CalibratedPolicy:
        path = Path(path)
        data = json.loads(path.read_text())
        required = {
            "schema_version",
            "status",
            "probe_sha256",
            "training_manifest_sha256",
            "calibration_manifest_sha256",
            "threshold_hex",
            "fp32_cutoff_hex",
            "comparator",
            "score_dtype",
            "score_domain",
            "execution",
        }
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError("policy has missing or unknown fields")
        if data["schema_version"] != 1 or data["status"] != "calibrated_for_execution":
            raise ValueError("policy must attest calibration for this execution")
        if (data["comparator"], data["score_dtype"], data["score_domain"]) != (
            ">=",
            "float32",
            "sigmoid_probability",
        ):
            raise ValueError("unsupported policy score or comparison semantics")
        for name in ("probe_sha256", "training_manifest_sha256", "calibration_manifest_sha256"):
            if not isinstance(data[name], str) or not re.fullmatch(r"[0-9a-f]{64}", data[name]):
                raise ValueError(f"invalid {name}")
        if sha256_file(training_manifest) != data["training_manifest_sha256"]:
            raise ValueError("training manifest hash mismatch")
        if sha256_file(calibration_manifest) != data["calibration_manifest_sha256"]:
            raise ValueError("calibration manifest hash mismatch")
        try:
            threshold = float.fromhex(data["threshold_hex"])
            cutoff = float.fromhex(data["fp32_cutoff_hex"])
        except (ValueError, TypeError) as error:
            raise ValueError("invalid hexadecimal threshold or cutoff") from error
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("invalid threshold")
        if cutoff != fp32_cutoff_for_ge(threshold):
            raise ValueError("FP32 cutoff does not preserve the host comparison")
        execution = data["execution"]
        if not isinstance(execution, dict) or set(execution) != set(TEXT_FIELDS + RUNTIME_FIELDS):
            raise ValueError("policy execution fingerprint has missing or unknown fields")
        try:
            training = json.loads(Path(training_manifest).read_text())
            calibration = json.loads(Path(calibration_manifest).read_text())
        except (ValueError, TypeError) as error:
            raise ValueError("training and calibration manifests must be JSON objects") from error
        training_fields = {
            "schema_version",
            "kind",
            "model_id",
            "model_revision",
            "score_layer",
            "dataset",
            "training_groups",
            "training_data_sha256",
            "training_code_sha256",
        }
        calibration_fields = {
            "schema_version",
            "kind",
            "probe_sha256",
            "execution",
            "threshold_hex",
            "source",
            "source_revision",
            "calibration_groups",
            "score_trace_sha256",
            "target_false_interruption_rate",
            "method",
        }
        if not isinstance(training, dict) or not training_fields <= set(training):
            raise ValueError("training manifest is missing required provenance")
        if not isinstance(calibration, dict) or not calibration_fields <= set(calibration):
            raise ValueError("calibration manifest is missing required provenance")
        if training["schema_version"] != 1 or training["kind"] != "probe_training":
            raise ValueError("unsupported training manifest")
        if calibration["schema_version"] != 1 or calibration["kind"] != "threshold_calibration":
            raise ValueError("unsupported calibration manifest")
        for document, fields in (
            (training, ("training_data_sha256", "training_code_sha256")),
            (calibration, ("score_trace_sha256",)),
        ):
            for field_name in fields:
                if not isinstance(document[field_name], str) or not re.fullmatch(
                    r"[0-9a-f]{64}", document[field_name]
                ):
                    raise ValueError(f"invalid manifest field {field_name}")
        if (
            not isinstance(training["training_groups"], int)
            or isinstance(training["training_groups"], bool)
            or training["training_groups"] < 1
            or not isinstance(calibration["calibration_groups"], int)
            or isinstance(calibration["calibration_groups"], bool)
            or calibration["calibration_groups"] < 1
        ):
            raise ValueError("training and calibration group counts must be positive")
        for document, fields in (
            (training, ("model_id", "model_revision", "dataset")),
            (calibration, ("source", "source_revision", "method")),
        ):
            if any(not isinstance(document[field], str) or not document[field] for field in fields):
                raise ValueError("manifest provenance strings must be nonempty")
        target = calibration["target_false_interruption_rate"]
        if (
            isinstance(target, bool)
            or not isinstance(target, (int, float))
            or not math.isfinite(target)
            or not 0 <= target <= 1
        ):
            raise ValueError("invalid calibration target")
        if (
            calibration["probe_sha256"] != data["probe_sha256"]
            or calibration["execution"] != execution
            or calibration["threshold_hex"] != data["threshold_hex"]
        ):
            raise ValueError("calibration manifest does not match the policy")
        return cls(
            data["probe_sha256"],
            data["training_manifest_sha256"],
            data["calibration_manifest_sha256"],
            threshold,
            cutoff,
            MappingProxyType(dict(execution)),
            MappingProxyType(
                {
                    key: training[key]
                    for key in ("model_id", "model_revision", "score_layer", "dataset")
                }
            ),
            sha256_file(path),
            _POLICY_LOAD_TOKEN,
        )

    def validate(
        self,
        model,
        *,
        threshold: float,
        cache,
        cached_forward,
        text_identity: dict[str, Any] | None,
        batch_size: int,
    ) -> None:
        metadata = getattr(model, "probe_metadata", None)
        if (
            metadata is None
            or metadata.format_version != 2
            or model.scorer_provenance != "artifact_v2"
        ):
            raise ValueError("calibrated enforcement requires a version 2 trained probe artifact")
        if model.probe_sha256 != self.probe_sha256:
            raise ValueError("policy and loaded probe hashes differ")
        if metadata.training_manifest_sha256 != self.training_manifest_sha256:
            raise ValueError("probe and policy training manifest hashes differ")
        for field_name, value in self.training_details.items():
            if getattr(metadata, field_name) != value:
                raise ValueError(f"probe and training manifest disagree on {field_name}")
        if float(threshold) != self.threshold:
            raise ValueError("threshold differs from the frozen policy")
        scorer = model.scorer
        if not hasattr(scorer, "weight") or not hasattr(scorer, "bias"):
            raise ValueError("unsupported scorer for calibrated enforcement")
        weights = scorer.weight.detach().float().cpu().contiguous().numpy().tobytes()
        weights += scorer.bias.detach().float().cpu().contiguous().numpy().tobytes()
        if hashlib.sha256(weights).hexdigest() != model.probe_weights_sha256:
            raise ValueError("loaded probe parameters changed after artifact loading")
        if text_identity is None or set(text_identity) != set(TEXT_FIELDS):
            raise ValueError("explicit tokenizer and chat-template identity is required")
        meta_fields = (
            "model_id",
            "model_revision",
            "tokenizer_id",
            "tokenizer_revision",
            "chat_template_sha256",
            "enable_thinking",
            "score_layer",
        )
        for field_name in meta_fields:
            if getattr(metadata, field_name) != self.execution[field_name]:
                raise ValueError(f"probe and policy disagree on {field_name}")
        observed = runtime_identity(model, cache, cached_forward, batch_size) | text_identity
        for field_name, value in observed.items():
            if value != self.execution[field_name] or type(value) is not type(
                self.execution[field_name]
            ):
                raise ValueError(f"policy execution mismatch for {field_name}")
        if cached_forward is not None and not hasattr(cached_forward, "_torchdynamo_orig_callable"):
            raise ValueError("compiled policy requires a torch.compile decode callable")
