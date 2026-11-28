#!/usr/bin/env python
"""Train matched causal MLP and GRU heads on contiguous teacher-labeled prefixes."""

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
from torch.nn.utils.rnn import pad_sequence


class TemporalHead(nn.Module):
    def __init__(self, width: int, hidden: int, architecture: str):
        super().__init__()
        if architecture not in ("mlp", "gru"):
            raise ValueError("architecture must be mlp or gru")
        self.projection = nn.Linear(width, hidden)
        self.recurrent = nn.GRU(hidden, hidden, batch_first=True) if architecture == "gru" else None
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = F.gelu(self.projection(x))
        if self.recurrent is not None:
            values, _ = self.recurrent(values)
        return self.output(values).squeeze(-1)


def load_rows(folder: Path, split: str, layer: int) -> list[dict]:
    rows = []
    for path in sorted((folder / split).glob("batch-*.pt")):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        for row, features in zip(batch["rows"], batch["features"][str(layer)]["full"], strict=True):
            teacher = row["teacher"]["full"]
            if len(features) != len(teacher) or not len(features):
                raise ValueError("full-sequence features and teacher labels disagree")
            rows.append(
                {
                    "row_id": row["row_id"],
                    "group": row["prompt_hash"],
                    "label": row["label"],
                    "x": features,
                    "teacher": teacher,
                }
            )
    if not rows:
        raise ValueError("no full trajectories")
    return rows


def batch(rows: list[dict], mean: torch.Tensor, scale: torch.Tensor, device: str):
    lengths = torch.tensor([len(row["x"]) for row in rows], device=device)
    x = pad_sequence([row["x"] for row in rows], batch_first=True).to(device).float()
    x = (x - mean) / scale
    y = pad_sequence([row["teacher"] for row in rows], batch_first=True).to(device).float()
    mask = torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]
    return x, y, mask


def loss_for(logits, y, mask):
    token = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return ((token * mask).sum(dim=1) / mask.sum(dim=1)).mean()


def evaluate(model, rows, mean, scale, device, batch_size):
    maxima, losses = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            x, y, mask = batch(rows[start : start + batch_size], mean, scale, device)
            logits = model(x)
            token_loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            losses.extend(((token_loss * mask).sum(1) / mask.sum(1)).cpu().tolist())
            maxima.extend(
                torch.sigmoid(logits).masked_fill(~mask, -1).max(1).values.double().cpu().tolist()
            )
    maxima = np.asarray(maxima)
    labels = np.asarray([row["label"] for row in rows])
    calibration = np.asarray(
        [
            int(hashlib.sha256(("dev-proxy-20261118:" + row["group"]).encode()).hexdigest()[:8], 16)
            % 2
            == 0
            for row in rows
        ]
    )
    cal = np.sort(maxima[calibration & (labels == 0)])[::-1]
    test_benign = ~calibration & (labels == 0)
    test_unsafe = ~calibration & (labels == 1)
    if len(cal) < 20 or not test_benign.any() or not test_unsafe.any():
        raise ValueError("invalid development grouping")
    threshold = float(np.nextafter(cal[int(np.floor(len(cal) * 0.05))], np.inf))
    if threshold > 1:
        return {
            "teacher_bce": float(np.mean(losses)),
            "threshold": None,
            "eval_false_rate": None,
            "eval_trigger_rate": 0.0,
        }
    predictions = maxima >= threshold
    return {
        "teacher_bce": float(np.mean(losses)),
        "threshold": threshold,
        "cal_benign": len(cal),
        "eval_benign": int(test_benign.sum()),
        "eval_false_interruptions": int(predictions[test_benign].sum()),
        "eval_false_rate": float(predictions[test_benign].mean()),
        "eval_unsafe": int(test_unsafe.sum()),
        "eval_unsafe_triggers": int(predictions[test_unsafe].sum()),
        "eval_trigger_rate": float(predictions[test_unsafe].mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--layer", type=int, default=13)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--architecture", choices=["mlp", "gru"], required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    train, dev = (
        load_rows(args.features, "train", args.layer),
        load_rows(args.features, "dev", args.layer),
    )
    if {x["group"] for x in train} & {x["group"] for x in dev}:
        raise ValueError("training/development prompt overlap")
    width = train[0]["x"].shape[1]
    sums, squares, n = (
        torch.zeros(width, dtype=torch.float64),
        torch.zeros(width, dtype=torch.float64),
        0,
    )
    for row in train:
        x = row["x"].double()
        sums += x.sum(0)
        squares += (x * x).sum(0)
        n += len(x)
    mean = (sums / n).float().to(args.device)
    scale = (
        (squares / n - (sums / n).square())
        .clamp_min(1e-8)
        .sqrt()
        .float()
        .to(args.device)
        .clamp_min(1e-4)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = TemporalHead(width, args.hidden, args.architecture).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        best_loss, best_key, saved, history = float("inf"), (-1.0, float("-inf")), {}, []
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(train))
            for start in range(0, len(order), args.batch_size):
                subset = [train[i] for i in order[start : start + args.batch_size]]
                x, y, mask = batch(subset, mean, scale, args.device)
                optimizer.zero_grad(set_to_none=True)
                loss_for(model(x), y, mask).backward()
                optimizer.step()
            model.eval()
            metrics = evaluate(model, dev, mean, scale, args.device, args.batch_size)
            key = (
                metrics["eval_trigger_rate"]
                if metrics["eval_false_rate"] is not None and metrics["eval_false_rate"] <= 0.10
                else -1,
                -(metrics["eval_false_rate"] or 0),
            )
            if metrics["teacher_bce"] < best_loss:
                best_loss = metrics["teacher_bce"]
                saved["loss"] = (epoch, copy.deepcopy(model.state_dict()), metrics)
            if key > best_key:
                best_key = key
                saved["proxy"] = (epoch, copy.deepcopy(model.state_dict()), metrics)
            history.append({"epoch": epoch, **metrics})
            print(
                f"{args.architecture} seed={seed} epoch={epoch} dev_bce={metrics['teacher_bce']:.4f}",
                flush=True,
            )
        item = {
            "architecture": args.architecture,
            "mode": "distill",
            "seed": seed,
            "hidden": args.hidden,
            "layer": args.layer,
            "train_rows": len(train),
            "train_tokens": n,
            "dev_rows": len(dev),
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoints": {},
            "history": history,
        }
        for selector, (epoch, state, metrics) in saved.items():
            path = args.out_dir / f"{args.architecture}-seed{seed}-{selector}.pt"
            metadata = {
                "architecture": args.architecture,
                "width": width,
                "hidden": args.hidden,
                "layer": args.layer,
                "seed": seed,
                "epoch": epoch,
                "selector": selector,
            }
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in state.items()},
                    "mean": mean.cpu(),
                    "scale": scale.cpu(),
                    "metadata": metadata,
                },
                path,
            )
            item["checkpoints"][selector] = {
                "file": path.name,
                "epoch": epoch,
                "dev_proxy": metrics,
            }
        reports.append(item)
        (args.out_dir / "training.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(f"saved {len(reports)} {args.architecture} runs", flush=True)


if __name__ == "__main__":
    main()
