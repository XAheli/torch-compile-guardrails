#!/usr/bin/env python
"""Fit three linear heads on frozen endpoint features, selecting on development data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from torch_compile_guardrails.scoring import ProbeMetadata, save_probe


def load_split(directory: Path) -> tuple[torch.Tensor, torch.Tensor]:
    chunks = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in sorted(directory.glob("batch-*.pt"))
    ]
    if not chunks:
        raise ValueError(f"no feature shards in {directory}")
    return torch.cat([chunk["endpoints"].float() for chunk in chunks]), torch.cat(
        [chunk["labels"].float() for chunk in chunks]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    args = parser.parse_args()
    manifest = json.loads((args.features / "manifest.json").read_text())
    train_x, train_y = load_split(args.features / "train")
    dev_x, dev_y = load_split(args.features / "dev")
    mean = train_x.mean(dim=0)
    scale = train_x.std(dim=0).clamp_min(1e-4)
    train_x, train_y = ((train_x - mean) / scale).cuda(), train_y.cuda()
    dev_x, dev_y = ((dev_x - mean) / scale).cuda(), dev_y.cuda()
    mean, scale = mean.cuda(), scale.cuda()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        classifier = torch.nn.Linear(train_x.shape[1], 1, device="cuda")
        optimizer = torch.optim.AdamW(
            classifier.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best_loss, best_epoch, best_weight, best_bias = math.inf, 0, None, None
        for epoch in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(classifier(train_x).squeeze(1), train_y).backward()
            optimizer.step()
            with torch.no_grad():
                dev_loss = float(loss_fn(classifier(dev_x).squeeze(1), dev_y))
                if dev_loss < best_loss:
                    best_loss, best_epoch = dev_loss, epoch + 1
                    # Convert the standardized linear head to raw feature units.
                    best_weight = classifier.weight[0].detach().clone() / scale
                    best_bias = classifier.bias[0].detach().clone() - (best_weight * mean).sum()
        if best_weight is None or best_bias is None:
            raise RuntimeError("probe optimization did not produce finite validation loss")
        path = args.out_dir / f"probe-seed-{seed}.pt"
        save_probe(
            path,
            best_weight,
            best_bias,
            ProbeMetadata(
                model_id=manifest["model"],
                score_layer=manifest["layer"],
                hidden_size=train_x.shape[1],
                dataset=f"nemotron-grouped-text-response-endpoint-{manifest['format']}",
            ),
        )
        reports.append(
            {
                "seed": seed,
                "train_rows": len(train_y),
                "dev_rows": len(dev_y),
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_dev_bce": best_loss,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "artifact": path.name,
            }
        )
        print(json.dumps(reports[-1]), flush=True)
    (args.out_dir / "training.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
