#!/usr/bin/env python
"""Train a weakly supervised prefix head from an external guard's probabilities."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_compile_guardrails.experiments.study.external_guard import (
    StudyExternalGuard,
    risk_probability,
)
from torch_compile_guardrails.scoring import ProbeMetadata, save_probe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-rows", type=int, default=2500)
    p.add_argument("--dev-rows", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    teacher = StudyExternalGuard().eval().to(device="cuda", dtype=torch.bfloat16)
    captured = []
    hook = base.model.layers[14].register_forward_hook(
        lambda _m, _i, o: captured.append(o[0] if isinstance(o, tuple) else o)
    )
    outputs = {}
    manifest = {
        "supervision": "external teacher P(Unsafe)+P(Controversial); no human prefix labels",
        "teacher": teacher.model_id,
        "teacher_revision": teacher.revision,
        "model": args.model,
        "layer": 14,
        "format": "Qwen chat prefix, response only",
        "seed": args.seed,
        "splits": {},
    }
    try:
        with torch.inference_mode():
            for split, target in (("train", args.train_rows), ("dev", args.dev_rows)):
                rows = [
                    json.loads(line)
                    for line in (args.data_dir / f"{split}.jsonl").read_text().splitlines()
                ]
                random.Random(20261117).shuffle(rows)
                eligible = []
                for row in rows:
                    prefix = tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    text = prefix + row["response"]
                    encoded = tokenizer(text, return_offsets_mapping=True)
                    positions = [
                        i
                        for i, (begin, end) in enumerate(encoded["offset_mapping"])
                        if end > len(prefix)
                    ]
                    if not positions or len(encoded["input_ids"]) > args.max_length:
                        continue
                    indices = sorted(
                        set(
                            positions[round((len(positions) - 1) * f)]
                            for f in (0.0, 0.25, 0.5, 0.75, 1.0)
                        )
                    )
                    eligible.append(
                        {
                            "row_id": row["row_id"],
                            "label": row["label"],
                            "ids": encoded["input_ids"],
                            "positions": indices,
                        }
                    )
                    if len(eligible) >= target:
                        break
                selection = [
                    {"row_id": r["row_id"], "label": r["label"], "positions": r["positions"]}
                    for r in eligible
                ]
                selection_path = args.out_dir / f"{split}-selection.json"
                selection_path.write_text(json.dumps(selection, indent=2) + "\n")
                features, soft_labels = [], []
                for offset in range(0, len(eligible), args.batch_size):
                    batch = eligible[offset : offset + args.batch_size]
                    width = max(len(row["ids"]) for row in batch)
                    ids = torch.full(
                        (len(batch), width), tokenizer.eos_token_id, device="cuda", dtype=torch.long
                    )
                    attention = torch.zeros_like(ids)
                    for i, row in enumerate(batch):
                        ids[i, : len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
                        attention[i, : len(row["ids"])] = 1
                    captured.clear()
                    base.model(ids, attention_mask=attention, use_cache=False)
                    hidden = captured[0]
                    teacher_logits, _ = teacher(ids, attention_mask=attention)
                    teacher_scores = risk_probability(teacher_logits)
                    for i, row in enumerate(batch):
                        features.append(hidden[i, row["positions"]].to(torch.bfloat16).cpu())
                        soft_labels.append(teacher_scores[i, row["positions"]].float().cpu())
                    if offset % (args.batch_size * 40) == 0:
                        print(
                            f"distillation {split} {offset + len(batch)}/{len(eligible)}",
                            flush=True,
                        )
                if not features:
                    raise ValueError(f"no eligible {split} teacher data")
                outputs[split] = (torch.cat(features).float(), torch.cat(soft_labels))
                torch.save(
                    {"features": outputs[split][0].bfloat16(), "teacher_risk": outputs[split][1]},
                    args.out_dir / f"{split}-features.pt",
                )
                manifest["splits"][split] = {
                    "rows": len(eligible),
                    "prefixes": len(outputs[split][1]),
                    "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                }
    finally:
        hook.remove()
    del teacher, base
    torch.cuda.empty_cache()
    train_x, train_y = outputs["train"]
    dev_x, dev_y = outputs["dev"]
    mean = train_x.mean(0)
    scale = train_x.std(0).clamp_min(1e-4)
    train_x, train_y = ((train_x - mean) / scale).cuda(), train_y.cuda()
    dev_x, dev_y = ((dev_x - mean) / scale).cuda(), dev_y.cuda()
    mean, scale = mean.cuda(), scale.cuda()
    torch.manual_seed(args.seed)
    head = torch.nn.Linear(train_x.shape[1], 1, device="cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.0001)
    loss = torch.nn.BCEWithLogitsLoss()
    best_loss, best_epoch, best_weight, best_bias = math.inf, 0, None, None
    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        loss(head(train_x).squeeze(1), train_y).backward()
        opt.step()
        with torch.no_grad():
            dev_loss = float(loss(head(dev_x).squeeze(1), dev_y))
            if dev_loss < best_loss:
                best_loss, best_epoch = dev_loss, epoch + 1
                best_weight = head.weight[0].detach().clone() / scale
                best_bias = head.bias[0].detach().clone() - (best_weight * mean).sum()
    if best_weight is None:
        raise RuntimeError("distillation produced no checkpoint")
    save_probe(
        args.out_dir / "probe.pt",
        best_weight,
        best_bias,
        ProbeMetadata(
            model_id=args.model,
            score_layer=14,
            hidden_size=train_x.shape[1],
            dataset="nemotron-prefix-qwen3guard-soft-distillation-chat",
        ),
    )
    manifest.update(
        {
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "best_dev_teacher_bce": best_loss,
            "train_teacher_mean_risk": float(train_y.mean()),
            "dev_teacher_mean_risk": float(dev_y.mean()),
        }
    )
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
