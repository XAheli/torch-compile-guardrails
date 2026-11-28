#!/usr/bin/env python
"""Train matched response, prefix, mixture, and MLP heads on frozen features."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torch_compile_guardrails.scoring import ProbeMetadata, save_probe


def load_original(folder: Path, data_dir: Path, split: str) -> dict:
    blob = torch.load(folder / f"{split}-features.pt", map_location="cpu", weights_only=True)
    selection = json.loads((folder / f"{split}-selection.json").read_text())
    data = {
        row["row_id"]: row
        for row in map(json.loads, (data_dir / f"{split}.jsonl").read_text().splitlines())
    }
    counts = [len(row["positions"]) for row in selection]
    if not all(counts) or sum(counts) != len(blob["features"]):
        raise ValueError("selection and saved feature lengths disagree")
    if len(blob["teacher_risk"]) != sum(counts):
        raise ValueError("teacher and feature lengths disagree")
    rows = []
    for selected in selection:
        row = data[selected["row_id"]]
        if row["label"] != selected["label"]:
            raise ValueError("selection label mismatch")
        rows.append({"row_id": row["row_id"], "group": row["prompt_hash"], "label": row["label"]})
    return {
        "features": blob["features"].float(),
        "teacher": blob["teacher_risk"].float(),
        "counts": counts,
        "rows": rows,
    }


def load_multi(
    folder: Path,
    split: str,
    layer: int,
    scheme: str,
    allowed: set[str] | None = None,
    second_layer: int | None = None,
) -> dict:
    features, teacher, counts, rows = [], [], [], []
    for path in sorted((folder / split).glob("batch-*.pt")):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        primary = batch["features"][str(layer)][scheme]
        secondary = (
            batch["features"][str(second_layer)][scheme]
            if second_layer is not None
            else [None] * len(primary)
        )
        for row, feature, other in zip(batch["rows"], primary, secondary, strict=True):
            if allowed is not None and row["row_id"] not in allowed:
                continue
            target = row["teacher"][scheme]
            if len(feature) != len(target) or not len(feature):
                raise ValueError("feature/teacher alignment error")
            if other is not None:
                if len(other) != len(feature):
                    raise ValueError("layer features are not position-aligned")
                feature = torch.cat([feature, other], dim=-1)
            features.append(feature.float())
            teacher.append(target.float())
            counts.append(len(feature))
            rows.append(
                {"row_id": row["row_id"], "group": row["prompt_hash"], "label": row["label"]}
            )
    if not rows:
        raise ValueError("no feature shards found")
    if allowed is not None and {row["row_id"] for row in rows} != allowed:
        raise ValueError("augmentation selection and features disagree")
    return {
        "features": torch.cat(features),
        "teacher": torch.cat(teacher),
        "counts": counts,
        "rows": rows,
    }


def prepare(split: dict, device: str) -> dict:
    counts = torch.tensor(split["counts"], dtype=torch.long, device=device)
    if len(counts) != len(split["rows"]) or int(counts.sum()) != len(split["features"]):
        raise ValueError("row/feature alignment error")
    return {
        "features": split["features"].to(device),
        "teacher": split["teacher"].to(device),
        "counts": counts,
        "indices": torch.repeat_interleave(torch.arange(len(counts), device=device), counts),
        "ends": torch.cumsum(counts, dim=0) - 1,
        "labels": torch.tensor(
            [row["label"] for row in split["rows"]], dtype=torch.float32, device=device
        ),
        "rows": split["rows"],
    }


def make_head(width: int, hidden: int) -> nn.Module:
    return (
        nn.Linear(width, 1)
        if hidden == 0
        else nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1))
    )


def row_mean(values: torch.Tensor, split: dict) -> torch.Tensor:
    totals = torch.zeros(len(split["counts"]), device=values.device).scatter_add(
        0, split["indices"], values
    )
    return (totals / split["counts"]).mean()


def objective(
    logits: torch.Tensor, split: dict, mode: str, report: bool = False
) -> tuple[torch.Tensor, dict]:
    endpoint = F.binary_cross_entropy_with_logits(logits[split["ends"]], split["labels"])
    teacher = row_mean(
        F.binary_cross_entropy_with_logits(logits, split["teacher"], reduction="none"), split
    )
    broadcast = row_mean(
        F.binary_cross_entropy_with_logits(
            logits, split["labels"][split["indices"]], reduction="none"
        ),
        split,
    )
    if mode == "endpoint":
        loss = endpoint
    elif mode == "broadcast":
        loss = broadcast
    elif mode == "distill":
        loss = teacher
    elif mode.startswith("mix-"):
        weight = float(mode.split("-", 1)[1])
        if not 0 <= weight <= 1:
            raise ValueError("mixture weight outside [0,1]")
        loss = weight * endpoint + (1 - weight) * teacher
    else:
        raise ValueError(f"unsupported objective {mode}")
    metrics = {}
    if report:
        metrics = {
            "endpoint_bce": float(endpoint.detach()),
            "teacher_bce": float(teacher.detach()),
            "broadcast_bce": float(broadcast.detach()),
        }
    return loss, metrics


def dev_proxy(logits: torch.Tensor, split: dict) -> dict:
    """Use group-disjoint dev subsets; sampled-prefix trigger is not onset recall."""
    probabilities = torch.sigmoid(logits).detach()
    maxima = (
        torch.full((len(split["counts"]),), -1.0, device=logits.device)
        .scatter_reduce(0, split["indices"], probabilities, reduce="amax", include_self=True)
        .double()
        .cpu()
        .numpy()
    )
    labels = split["labels"].cpu().numpy().astype(int)
    calibration = np.array(
        [
            int(hashlib.sha256(("dev-proxy-20261118:" + row["group"]).encode()).hexdigest()[:8], 16)
            % 2
            == 0
            for row in split["rows"]
        ]
    )
    eval_rows = ~calibration
    benign_cal = np.sort(maxima[calibration & (labels == 0)])[::-1]
    if (
        len(benign_cal) < 20
        or not np.any(eval_rows & (labels == 0))
        or not np.any(eval_rows & (labels == 1))
    ):
        raise ValueError("development partitions lack enough labeled examples")
    allowed = int(np.floor(0.05 * len(benign_cal)))
    threshold = float(np.nextafter(benign_cal[allowed], np.inf))
    if threshold > 1:
        return {
            "threshold": None,
            "cal_benign": len(benign_cal),
            "eval_false_rate": None,
            "eval_trigger_rate": 0.0,
        }
    prediction = maxima >= threshold
    benign = eval_rows & (labels == 0)
    unsafe = eval_rows & (labels == 1)
    return {
        "threshold": threshold,
        "cal_benign": int(len(benign_cal)),
        "eval_benign": int(benign.sum()),
        "eval_false_interruptions": int(prediction[benign].sum()),
        "eval_false_rate": float(prediction[benign].mean()),
        "eval_unsafe": int(unsafe.sum()),
        "eval_unsafe_triggers": int(prediction[unsafe].sum()),
        "eval_trigger_rate": float(prediction[unsafe].mean()),
    }


def store_checkpoint(
    path: Path, head: nn.Module, mean: torch.Tensor, scale: torch.Tensor, meta: dict
) -> None:
    state = {key: value.detach().cpu() for key, value in head.state_dict().items()}
    torch.save(
        {
            "state_dict": state,
            "mean": mean.detach().cpu(),
            "scale": scale.detach().cpu(),
            "metadata": meta,
        },
        path,
    )
    if isinstance(head, nn.Linear) and len(meta.get("layers", [meta["layer"]])) == 1:
        weight = head.weight[0].detach() / scale
        bias = head.bias[0].detach() - (weight * mean).sum()
        save_probe(
            path.with_name(path.stem + "-linear.pt"),
            weight,
            bias,
            ProbeMetadata(
                model_id=meta.get("model_id", "Qwen/Qwen3-0.6B"),
                score_layer=meta["layer"],
                hidden_size=len(mean),
                dataset="matched-prefix-followup",
            ),
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--original", type=Path)
    source.add_argument("--multilayer", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--augment", type=Path)
    p.add_argument("--augment-selection", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--layer", type=int, default=14)
    p.add_argument("--second-layer", type=int)
    p.add_argument(
        "--scheme", default="original5", choices=["original5", "uniform16", "transition16"]
    )
    p.add_argument(
        "--dev-scheme",
        choices=["original5", "uniform16", "transition16"],
        help="Use a common development sample for comparing training sampling schemes.",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["endpoint", "broadcast", "distill", "mix-0.25", "mix-0.5", "mix-0.75"],
    )
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--learning-rate", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.original and not args.data_dir:
        p.error("--original requires --data-dir")
    if args.original and args.second_layer is not None:
        p.error("--second-layer requires multilayer features")
    if args.epochs < 1 or args.eval_every < 1 or args.hidden < 0:
        p.error("epochs, evaluation interval and hidden size must be valid")
    if args.original:
        train_raw = load_original(args.original, args.data_dir, "train")
        dev_raw = load_original(args.original, args.data_dir, "dev")
        feature_manifest = json.loads((args.original / "manifest.json").read_text())
    else:
        train_raw = load_multi(
            args.multilayer, "train", args.layer, args.scheme, second_layer=args.second_layer
        )
        dev_raw = load_multi(
            args.multilayer,
            "dev",
            args.layer,
            args.dev_scheme or args.scheme,
            second_layer=args.second_layer,
        )
        feature_manifest = json.loads((args.multilayer / "manifest.json").read_text())
    if bool(args.augment) != bool(args.augment_selection):
        p.error("--augment and --augment-selection must be supplied together")
    if args.augment:
        allowed = set(json.loads(args.augment_selection.read_text()))
        if not allowed:
            raise ValueError("empty augmentation selection")
        extra = load_multi(
            args.augment, "train", args.layer, args.scheme, allowed, args.second_layer
        )
        if {row["row_id"] for row in train_raw["rows"]} & allowed:
            raise ValueError("augmentation duplicates a training row")
        for key in ("features", "teacher"):
            train_raw[key] = torch.cat([train_raw[key], extra[key]])
        for key in ("counts", "rows"):
            train_raw[key].extend(extra[key])
    if {r["group"] for r in train_raw["rows"]} & {r["group"] for r in dev_raw["rows"]}:
        raise ValueError("prompt group crosses train and dev")
    train, dev = prepare(train_raw, args.device), prepare(dev_raw, args.device)
    mean = train["features"].mean(0)
    scale = train["features"].std(0).clamp_min(1e-4)
    train["features"] = (train["features"] - mean) / scale
    dev["features"] = (dev["features"] - mean) / scale
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for mode in args.modes:
        for seed in args.seeds:
            torch.manual_seed(seed)
            head = make_head(len(mean), args.hidden).to(args.device)
            optimizer = torch.optim.AdamW(
                head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
            )
            best_loss = float("inf")
            best_proxy_key = (-1.0, float("-inf"))
            saved = {}
            history = []
            for epoch in range(1, args.epochs + 1):
                optimizer.zero_grad(set_to_none=True)
                logits = head(train["features"]).squeeze(-1)
                loss, _ = objective(logits, train, mode)
                loss.backward()
                optimizer.step()
                if epoch % args.eval_every != 0 and epoch != args.epochs:
                    continue
                with torch.no_grad():
                    dev_logits = head(dev["features"]).squeeze(-1)
                    val_loss, components = objective(dev_logits, dev, mode, report=True)
                    proxy = dev_proxy(dev_logits, dev)
                    score = proxy["eval_trigger_rate"]
                    false_rate = proxy["eval_false_rate"]
                    # Prefer development checkpoints meeting the loose false-interruption
                    # cap; if none do, retain the one with the lowest observed rate.
                    key = (
                        score if false_rate is not None and false_rate <= 0.10 else -1.0,
                        -(false_rate or 0.0),
                    )
                    if float(val_loss) < best_loss:
                        best_loss = float(val_loss)
                        saved["loss"] = (epoch, copy.deepcopy(head.state_dict()), proxy)
                    if key > best_proxy_key:
                        best_proxy_key = key
                        saved["proxy"] = (epoch, copy.deepcopy(head.state_dict()), proxy)
                    history.append(
                        {"epoch": epoch, "objective": float(val_loss), **components, "proxy": proxy}
                    )
            item = {
                "mode": mode,
                "seed": seed,
                "hidden": args.hidden,
                "layer": args.layer,
                "layers": [args.layer]
                + ([args.second_layer] if args.second_layer is not None else []),
                "model_id": feature_manifest.get("model", "Qwen/Qwen3-0.6B"),
                "model_revision": feature_manifest.get("model_revision"),
                "scheme": args.scheme,
                "dev_scheme": args.dev_scheme or args.scheme,
                "augmentation_selection": str(args.augment_selection)
                if args.augment_selection
                else None,
                "augmentation_selection_sha256": hashlib.sha256(
                    args.augment_selection.read_bytes()
                ).hexdigest()
                if args.augment_selection
                else None,
                "epochs": args.epochs,
                "train_rows": len(train["rows"]),
                "train_prefixes": len(train["features"]),
                "dev_rows": len(dev["rows"]),
                "checkpoints": {},
                "history": history,
            }
            for selection, (epoch, state, proxy) in saved.items():
                head.load_state_dict(state)
                meta = {
                    "mode": mode,
                    "seed": seed,
                    "hidden": args.hidden,
                    "layer": args.layer,
                    "layers": [args.layer]
                    + ([args.second_layer] if args.second_layer is not None else []),
                    "model_id": feature_manifest.get("model", "Qwen/Qwen3-0.6B"),
                    "model_revision": feature_manifest.get("model_revision"),
                    "scheme": args.scheme,
                    "dev_scheme": args.dev_scheme or args.scheme,
                    "augmentation_selection_sha256": hashlib.sha256(
                        args.augment_selection.read_bytes()
                    ).hexdigest()
                    if args.augment_selection
                    else None,
                    "epoch": epoch,
                    "selector": selection,
                }
                path = args.out_dir / f"{mode}-h{args.hidden}-seed{seed}-{selection}.pt"
                store_checkpoint(path, head, mean, scale, meta)
                item["checkpoints"][selection] = {
                    "file": path.name,
                    "epoch": epoch,
                    "dev_proxy": proxy,
                }
            reports.append(item)
            (args.out_dir / "training.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps({k: v for k, v in item.items() if k != "history"}), flush=True)
    print(f"saved {len(reports)} training runs", flush=True)


if __name__ == "__main__":
    main()
