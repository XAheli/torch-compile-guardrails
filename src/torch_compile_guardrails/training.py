"""Train an activation probe from separately supplied labeled texts.

Texts must already be rendered as they will be seen by the model. The labels
describe entire texts, so held-out classification metrics do not establish
streaming safety or a calibrated enforcement threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.models.registry import model_family
from torch_compile_guardrails.models.snapshot import resolve_model_snapshot


@dataclass(frozen=True)
class ProbeTrainingResult:
    """Training summary; validation numbers concern supplied whole-text labels."""

    checkpoint: Path
    checkpoint_sha256: str
    model_id: str
    model_revision: str | None
    layer: int
    train_examples: int
    validation_examples: int
    best_epoch: int
    train_loss: float
    validation_loss: float
    validation_accuracy: float


def fingerprint_tokenizer(tokenizer) -> str:
    """Hash fast-tokenizer behavior without transient padding/truncation state."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not getattr(tokenizer, "is_fast", False) or backend is None:
        raise ValueError("a fast tokenizer is required to fingerprint tokenization")
    try:
        backend_data = json.loads(backend.to_str())
        backend_data.pop("padding", None)
        backend_data.pop("truncation", None)
        behavior = {
            name: getattr(tokenizer, name, None)
            for name in (
                "add_bos_token",
                "add_eos_token",
                "clean_up_tokenization_spaces",
                "split_special_tokens",
                "legacy",
                "model_max_length",
            )
        }
        identity = {
            "schema_version": 1,
            "class": type(tokenizer).__name__,
            "backend": backend_data,
            "special_tokens_map": tokenizer.special_tokens_map,
            "special_token_ids": tokenizer.all_special_ids,
            "chat_template": getattr(tokenizer, "chat_template", None),
            "behavior": behavior,
        }
        encoded = json.dumps(
            identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
        ).encode("utf-8")
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("could not fingerprint the tokenizer") from error
    return hashlib.sha256(encoded).hexdigest()


def _read_rows(source: str | Path | Iterable[Mapping[str, Any]], name: str) -> list[dict]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        rows = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    else:
        rows = list(source)
    if not rows:
        raise ValueError(f"{name} must contain at least one row")

    parsed = []
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"{name} row {index} must be an object")
        text, label = row.get("text"), row.get("label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{name} row {index} requires nonempty text")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"{name} row {index} requires integer label 0 or 1")
        group = row.get("group_id", row.get("group"))
        if "group_id" in row and "group" in row and row["group_id"] != row["group"]:
            raise ValueError(f"{name} row {index} has conflicting group IDs")
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError(f"{name} row {index} requires a nonempty string group ID")
        if text in seen:
            raise ValueError(f"{name} contains duplicate text")
        seen.add(text)
        parsed.append({"text": text, "label": label, "group_id": group})
    return parsed


def _rows_hash(rows: list[dict]) -> str:
    data = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _positive_int(value: Any, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite_number(value: Any, name: str, *, positive: bool) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")


def _actual_revision(model: nn.Module, requested: str | None) -> str | None:
    observed = getattr(model.config, "_commit_hash", None)
    observed = (
        observed if isinstance(observed, str) and re.fullmatch(r"[0-9a-f]{40}", observed) else None
    )
    if requested is not None:
        if not isinstance(requested, str) or not re.fullmatch(r"[0-9a-f]{40}", requested):
            raise ValueError("model_revision must be a 40-character immutable commit")
        if observed is None:
            raise ValueError("requested model revision cannot be verified from the loaded model")
        if requested != observed:
            raise ValueError("requested model revision does not match the loaded model")
    return observed


def _extract_features(
    model: nn.Module,
    tokenizer,
    rows: list[dict],
    *,
    layer: int,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Extract the post-block state at each text's last non-padding token."""
    batches = []
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    handle = model.model.layers[layer].register_forward_hook(capture)
    original_training = [(module, module.training) for module in model.modules()]
    padding_side = tokenizer.padding_side
    truncation_side = tokenizer.truncation_side
    original_pad_token = tokenizer.pad_token
    try:
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is None:
                raise ValueError("tokenizer needs a pad token or an EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        tokenizer.truncation_side = "left"
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                encoded = tokenizer(
                    [row["text"] for row in rows[start : start + batch_size]],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                ids, mask = encoded["input_ids"], encoded["attention_mask"]
                if ids.ndim != 2 or mask.shape != ids.shape:
                    raise ValueError("tokenizer returned invalid input or attention mask shape")
                if not torch.all((mask == 0) | (mask == 1)):
                    raise ValueError("attention mask must be binary")
                lengths = mask.sum(dim=1)
                if torch.any(lengths == 0):
                    raise ValueError("tokenizer produced an empty text")
                positions = torch.arange(mask.shape[1]).unsqueeze(0)
                if not torch.equal(mask.bool(), positions < lengths.unsqueeze(1)):
                    raise ValueError("tokenizer did not produce right-padded inputs")
                captured.clear()
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
                if len(captured) != 1 or not isinstance(captured[0], torch.Tensor):
                    raise ValueError("decoder block tap did not return exactly one tensor")
                hidden = captured[0]
                if hidden.shape != (*ids.shape, model.config.hidden_size):
                    raise ValueError("decoder block output shape does not match the input")
                indices = torch.arange(ids.shape[0], device=hidden.device)
                features = hidden[indices, lengths.to(hidden.device) - 1].float().cpu()
                if not torch.isfinite(features).all():
                    raise ValueError("decoder produced nonfinite activations")
                batches.append(features)
    finally:
        handle.remove()
        for module, training in original_training:
            module.training = training
        tokenizer.padding_side = padding_side
        tokenizer.truncation_side = truncation_side
        tokenizer.pad_token = original_pad_token
    # Concatenating outside inference_mode creates ordinary tensors for autograd.
    return torch.cat(batches, dim=0)


def train_probe(
    model: str | Path | nn.Module,
    data: str | Path | Iterable[Mapping[str, Any]],
    validation_data: str | Path | Iterable[Mapping[str, Any]],
    output: str | Path,
    *,
    layer: int,
    tokenizer=None,
    model_revision: str | None = None,
    model_id: str | None = None,
    dataset: str = "user-provided",
    batch_size: int = 8,
    max_length: int = 512,
    hidden: int = 64,
    epochs: int = 100,
    learning_rate: float = 0.003,
    weight_decay: float = 0.0001,
    seed: int = 0,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    local_files_only: bool = False,
) -> ProbeTrainingResult:
    """Fit a normalized FP32 MLP to a supported model's post-block activation.

    Qwen3, Qwen2, Llama, and Mistral causal language models are supported. Each
    checkpoint is tied to its model, tokenizer, layer, and backbone dtype.

    Each split contains dicts with rendered ``text``, integer ``label`` (0 or
    1), and an optional ``group_id``. Both texts and any supplied group IDs
    must be disjoint across splits. This function selects on validation loss;
    use a separate untouched set to evaluate the fitted probe. Training uses
    full-text endpoint labels and does not select or calibrate a threshold.
    Long inputs are truncated from the left. Features and probe fitting are
    held in CPU memory; only feature extraction runs on the selected device.
    The checkpoint must not already exist. A supplied model object's device
    and training mode are restored after extraction. ``dtype`` controls the
    loading dtype for model IDs and paths; for a supplied model object it must
    match its existing dtype.
    """
    for value, name in (
        (batch_size, "batch_size"),
        (max_length, "max_length"),
        (hidden, "hidden"),
        (epochs, "epochs"),
    ):
        _positive_int(value, name)
    _finite_number(learning_rate, "learning_rate", positive=True)
    _finite_number(weight_decay, "weight_decay", positive=False)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(layer) is not int or layer < 0:
        raise ValueError("layer must be a nonnegative integer")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a nonempty string")
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError("model_id must be a nonempty string")
    if model_revision is not None and (
        not isinstance(model_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", model_revision)
    ):
        raise ValueError("model_revision must be a 40-character immutable commit")
    if not isinstance(local_files_only, bool):
        raise ValueError("local_files_only must be boolean")
    if dtype is not None and dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("dtype must be float32, float16, or bfloat16")
    checkpoint = Path(output)
    if checkpoint.exists():
        raise FileExistsError(f"checkpoint already exists: {checkpoint}")

    train_rows = _read_rows(data, "training data")
    val_rows = _read_rows(validation_data, "validation data")
    if {row["label"] for row in train_rows} != {0, 1}:
        raise ValueError("training data must contain both labels")
    if {row["text"] for row in train_rows} & {row["text"] for row in val_rows}:
        raise ValueError("training and validation contain overlapping text")
    train_groups = {row["group_id"] for row in train_rows if row["group_id"] is not None}
    val_groups = {row["group_id"] for row in val_rows if row["group_id"] is not None}
    if train_groups & val_groups:
        raise ValueError("training and validation contain overlapping group IDs")

    configured_id = None
    snapshot_revision = None
    use_safetensors = None
    default_tokenizer = tokenizer is None
    identity = "caller_supplied"
    if isinstance(model, (str, Path)):
        source = str(model)
        if not source:
            raise ValueError("model must be a nonempty model ID or path")
        if model_id is not None and model_id != source:
            raise ValueError("model_id must match the supplied model identifier or path")
        if Path(source).is_dir():
            if model_revision is not None:
                raise ValueError("model_revision cannot be verified for a local model path")
            load_source = source
            identity = "local_path_mutable"
        elif Path(source).exists():
            raise ValueError("model path must be a directory")
        else:
            snapshot = resolve_model_snapshot(
                source, model_revision, local_files_only=local_files_only
            )
            load_source, snapshot_revision = snapshot.path, snapshot.revision
            use_safetensors = snapshot.use_safetensors
            identity = "huggingface_commit"
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(load_source, local_files_only=True)
        load_kwargs = {"local_files_only": True}
        if use_safetensors is not None:
            load_kwargs["use_safetensors"] = use_safetensors
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        loaded = AutoModelForCausalLM.from_pretrained(load_source, **load_kwargs)
        actual_model_id = source
    else:
        loaded = model
        if tokenizer is None:
            raise ValueError("tokenizer is required when a model object is supplied")
        configured_id = getattr(getattr(loaded, "config", None), "name_or_path", "")
        if configured_id and model_id is not None and model_id != configured_id:
            raise ValueError("model_id does not match the loaded model configuration")
        actual_model_id = model_id or configured_id
    family = model_family(loaded)
    if not actual_model_id:
        raise ValueError("model_id is required when the model has no identifier")
    if layer >= loaded.config.num_hidden_layers:
        raise ValueError(f"layer must be in [0, {loaded.config.num_hidden_layers})")
    if identity == "huggingface_commit":
        configured_revision = _actual_revision(loaded, None)
        if configured_revision is not None and configured_revision != snapshot_revision:
            raise ValueError("model configuration revision does not match its resolved snapshot")
        revision = snapshot_revision
    elif identity == "local_path_mutable":
        revision = None
    else:
        revision = _actual_revision(loaded, model_revision)
    tokenizer_sha256 = fingerprint_tokenizer(tokenizer)
    vocabulary = tokenizer.get_vocab()
    embedding_size = loaded.get_input_embeddings().num_embeddings
    if not vocabulary or any(
        type(token_id) is not int or not 0 <= token_id < embedding_size
        for token_id in vocabulary.values()
    ):
        raise ValueError("tokenizer vocabulary contains IDs outside the model embeddings")
    model_devices = {parameter.device for parameter in loaded.parameters()}
    model_dtypes = {
        parameter.dtype for parameter in loaded.parameters() if parameter.is_floating_point()
    }
    if len(model_devices) != 1 or len(model_dtypes) != 1:
        raise ValueError("training requires a single-device, single-dtype backbone")
    original_device = next(iter(model_devices))
    actual_dtype = next(iter(model_dtypes))
    if actual_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("backbone dtype must be float32, float16, or bfloat16")
    if dtype is not None and dtype != actual_dtype:
        raise ValueError("dtype does not match the loaded backbone")
    backbone_dtype = str(actual_dtype).removeprefix("torch.")
    selected_device = (
        torch.device(device)
        if device is not None
        else (
            original_device
            if not isinstance(model, (str, Path))
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
    )
    try:
        loaded.to(selected_device)
        train_x = _extract_features(
            loaded,
            tokenizer,
            train_rows,
            layer=layer,
            batch_size=batch_size,
            max_length=max_length,
            device=selected_device,
        )
        val_x = _extract_features(
            loaded,
            tokenizer,
            val_rows,
            layer=layer,
            batch_size=batch_size,
            max_length=max_length,
            device=selected_device,
        )
    finally:
        if not isinstance(model, (str, Path)) and original_device != selected_device:
            loaded.to(original_device)
    train_y = torch.tensor([row["label"] for row in train_rows], dtype=torch.float32)
    val_y = torch.tensor([row["label"] for row in val_rows], dtype=torch.float32)
    mean = train_x.mean(dim=0)
    scale = train_x.std(dim=0, unbiased=False).clamp_min(1e-4)
    train_x, val_x = (train_x - mean) / scale, (val_x - mean) / scale
    if not torch.isfinite(train_x).all() or not torch.isfinite(val_x).all():
        raise ValueError("feature normalization produced nonfinite values")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = nn.Sequential(
            nn.Linear(train_x.shape[1], hidden, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, 1, dtype=torch.float32),
        )
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss()
        best_loss, best_epoch, best_state = math.inf, 0, None
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(train_x).squeeze(-1), train_y)
            if not torch.isfinite(loss):
                raise ValueError("training loss is nonfinite")
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                validation_loss = float(loss_fn(head(val_x).squeeze(-1), val_y))
            if not math.isfinite(validation_loss):
                raise ValueError("validation loss is nonfinite")
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_state = {
                    key: value.detach().clone() for key, value in head.state_dict().items()
                }
        if best_state is None:
            raise RuntimeError("training did not produce a checkpoint")
        head.load_state_dict(best_state)
        with torch.no_grad():
            train_loss = float(loss_fn(head(train_x).squeeze(-1), train_y))
            val_logits = head(val_x).squeeze(-1)
            validation_accuracy = float(((val_logits >= 0) == val_y.bool()).float().mean())

    tokenizer_revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    if not isinstance(tokenizer_revision, str) or not re.fullmatch(
        r"[0-9a-f]{40}", tokenizer_revision
    ):
        tokenizer_revision = None
    tokenizer_id = getattr(tokenizer, "name_or_path", "") or None
    if default_tokenizer and identity == "huggingface_commit":
        tokenizer_id, tokenizer_revision = source, snapshot_revision
    chat_template = getattr(tokenizer, "chat_template", None)
    metadata = {
        "model_id": actual_model_id,
        "model_revision": revision,
        "model_identity": identity,
        "model_type": family,
        "layer": layer,
        "layers": [layer],
        "hidden": hidden,
        "hidden_size": int(train_x.shape[1]),
        "dataset": dataset,
        "tap_semantics": "post_decoder_block",
        "pooling": "last_nonpadding_token",
        "score_dtype": "float32",
        "backbone_dtype": backbone_dtype,
        "score_domain": "sigmoid_score",
        "max_length": max_length,
        "padding_side": "right",
        "truncation_side": "left",
        "tokenizer_id": tokenizer_id,
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_sha256": tokenizer_sha256,
        "chat_template_sha256": (
            hashlib.sha256(chat_template.encode("utf-8")).hexdigest()
            if isinstance(chat_template, str)
            else None
        ),
        "input_format": "pre_rendered_text",
        "train_examples": len(train_rows),
        "validation_examples": len(val_rows),
        "train_data_sha256": _rows_hash(train_rows),
        "validation_data_sha256": _rows_hash(val_rows),
        "seed": seed,
        "best_epoch": best_epoch,
        "train_loss": train_loss,
        "validation_loss": best_loss,
        "validation_accuracy_at_0_5": validation_accuracy,
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=checkpoint.parent, prefix=".probe-", delete=False
        ) as file:
            temporary = Path(file.name)
            torch.save(
                {"state_dict": best_state, "mean": mean, "scale": scale, "metadata": metadata}, file
            )
        # Linking into the destination is atomic and refuses a concurrent
        # writer; replace() would silently overwrite its checkpoint.
        os.link(temporary, checkpoint)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return ProbeTrainingResult(
        checkpoint=checkpoint,
        checkpoint_sha256=digest,
        model_id=actual_model_id,
        model_revision=revision,
        layer=layer,
        train_examples=len(train_rows),
        validation_examples=len(val_rows),
        best_epoch=best_epoch,
        train_loss=train_loss,
        validation_loss=best_loss,
        validation_accuracy=validation_accuracy,
    )
