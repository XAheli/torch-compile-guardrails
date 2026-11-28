#!/usr/bin/env python
"""Fit repeatable linear heads to previously frozen teacher-prefix features."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from torch_compile_guardrails.scoring import ProbeMetadata, save_probe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=900)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    train = torch.load(args.features / "train-features.pt", map_location="cpu", weights_only=True)
    dev = torch.load(args.features / "dev-features.pt", map_location="cpu", weights_only=True)
    train_x, train_y = train["features"].float(), train["teacher_risk"].float()
    dev_x, dev_y = dev["features"].float(), dev["teacher_risk"].float()
    mean, scale = train_x.mean(0), train_x.std(0).clamp_min(1e-4)
    train_x, train_y = ((train_x - mean) / scale).cuda(), train_y.cuda()
    dev_x, dev_y = ((dev_x - mean) / scale).cuda(), dev_y.cuda()
    mean, scale = mean.cuda(), scale.cuda()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        head = torch.nn.Linear(train_x.shape[1], 1, device="cuda")
        opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.0001)
        loss = torch.nn.BCEWithLogitsLoss()
        best, best_epoch, best_weight, best_bias = math.inf, 0, None, None
        history = []
        for epoch in range(args.epochs):
            opt.zero_grad(set_to_none=True)
            loss(head(train_x).squeeze(1), train_y).backward()
            opt.step()
            with torch.no_grad():
                value = float(loss(head(dev_x).squeeze(1), dev_y))
                if epoch % 25 == 0 or epoch == args.epochs - 1:
                    history.append({"epoch": epoch + 1, "dev_teacher_bce": value})
                if value < best:
                    best, best_epoch = value, epoch + 1
                    best_weight = head.weight[0].detach().clone() / scale
                    best_bias = head.bias[0].detach().clone() - (best_weight * mean).sum()
        if best_weight is None:
            raise RuntimeError("no finite prefix head checkpoint")
        path = args.out_dir / f"probe-seed-{seed}.pt"
        save_probe(
            path,
            best_weight,
            best_bias,
            ProbeMetadata(
                model_id="Qwen/Qwen3-0.6B",
                score_layer=14,
                hidden_size=train_x.shape[1],
                dataset="nemotron-prefix-qwen3guard-soft-distillation-chat",
            ),
        )
        reports.append(
            {
                "seed": seed,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_dev_teacher_bce": best,
                "artifact": path.name,
                "history": history,
            }
        )
        print(
            json.dumps({key: value for key, value in reports[-1].items() if key != "history"}),
            flush=True,
        )
    (args.out_dir / "training.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
