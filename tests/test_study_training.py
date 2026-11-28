import torch

from torch_compile_guardrails.experiments.study.train_heads import (
    make_head,
    objective,
    prepare,
    store_checkpoint,
)


def split_with_counts(counts):
    size = sum(counts)
    return prepare(
        {
            "features": torch.zeros(size, 2),
            "teacher": torch.tensor([0.1] * counts[0] + [0.9] * counts[1]),
            "counts": counts,
            "rows": [
                {"row_id": "a", "group": "a", "label": 0},
                {"row_id": "b", "group": "b", "label": 1},
            ],
        },
        "cpu",
    )


def test_prefix_objective_weights_responses_equally():
    short = split_with_counts([1, 1])
    duplicated = split_with_counts([8, 1])
    logits_short = torch.tensor([-2.0, 1.0])
    logits_long = torch.tensor([-2.0] * 8 + [1.0])
    loss_short, _ = objective(logits_short, short, "distill")
    loss_long, _ = objective(logits_long, duplicated, "distill")
    assert torch.allclose(loss_short, loss_long)


def test_exported_linear_head_matches_normalized_model(tmp_path):
    torch.manual_seed(4)
    head = make_head(4, 0)
    mean = torch.tensor([0.2, -0.4, 1.0, 0.5])
    scale = torch.tensor([0.5, 2.0, 0.3, 1.5])
    path = tmp_path / "checkpoint.pt"
    store_checkpoint(path, head, mean, scale, {"layer": 14})
    probe = torch.load(tmp_path / "checkpoint-linear.pt", weights_only=True)
    features = torch.randn(5, 4)
    expected = head((features - mean) / scale).squeeze(-1)
    actual = features @ probe["weight"] + probe["bias"]
    assert torch.allclose(expected, actual, atol=1e-6)
