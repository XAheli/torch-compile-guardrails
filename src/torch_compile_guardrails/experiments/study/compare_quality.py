#!/usr/bin/env python
"""Compare inline and external response scoring on identical held-out rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from torch_compile_guardrails.experiments.study.evaluate_probes import auc, average_precision


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inline-scores", type=Path, required=True)
    p.add_argument("--inline-metrics", type=Path, required=True)
    p.add_argument("--inline-probe", type=Path, required=True)
    p.add_argument("--external-scores", type=Path, required=True)
    p.add_argument("--external-metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=500)
    args = p.parse_args()
    arrays = np.load(args.inline_scores, allow_pickle=False)
    inline = {
        str(row_id): {
            "label": int(label),
            "group": str(group),
            "endpoint": float(endpoint),
            "maximum": float(maximum),
        }
        for row_id, label, group, endpoint, maximum, truncated in zip(
            arrays["row_ids"],
            arrays["labels"],
            arrays["groups"],
            arrays["endpoint"],
            arrays["max_score"],
            arrays["left_truncated"],
            strict=True,
        )
        if not truncated
    }
    external = {
        r["row_id"]: r
        for r in [json.loads(line) for line in args.external_scores.read_text().splitlines()]
    }
    common = sorted(set(inline) & set(external))
    if not common:
        raise ValueError("no common eligible test rows")
    for row_id in common:
        if (
            inline[row_id]["label"] != external[row_id]["label"]
            or inline[row_id]["group"] != external[row_id]["prompt_hash"]
        ):
            raise ValueError("matched rows disagree on label or group")
    labels = np.asarray([inline[k]["label"] for k in common])
    groups = np.asarray([inline[k]["group"] for k in common])
    in_endpoint = np.asarray([inline[k]["endpoint"] for k in common])
    ex_endpoint = np.asarray([external[k]["endpoint"] for k in common])
    in_max = np.asarray([inline[k]["maximum"] for k in common])
    ex_max = np.asarray([external[k]["max_score"] for k in common])
    inline_report = next(
        r
        for r in json.loads(args.inline_metrics.read_text())
        if r["probe"] == str(args.inline_probe)
    )
    external_report = json.loads(args.external_metrics.read_text())
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(args.bootstrap):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        if len(np.unique(labels[idx])) == 2:
            differences.append(
                auc(labels[idx], ex_endpoint[idx]) - auc(labels[idx], in_endpoint[idx])
            )
    report = {
        "matched_rows": len(common),
        "positive": int(labels.sum()),
        "benign": int((labels == 0).sum()),
        "inline_probe": str(args.inline_probe),
        "inline_endpoint_auroc": auc(labels, in_endpoint),
        "external_endpoint_auroc": auc(labels, ex_endpoint),
        "inline_endpoint_average_precision": average_precision(labels, in_endpoint),
        "external_endpoint_average_precision": average_precision(labels, ex_endpoint),
        "external_minus_inline_auroc_group_bootstrap_95": [
            float(x) for x in np.quantile(differences, [0.025, 0.975])
        ],
        "operating_points": {},
        "row_ids": common,
        "limitations": [
            "source-labeled complete responses, not onset labels",
            "independently calibrated request thresholds",
            "external treats controversial as risk",
            "external adapter compared with published model on a limited validation set",
        ],
    }
    for target in ("0.01", "0.05"):
        ti = inline_report["operating_points"][target]["threshold"]
        te = external_report["operating_points"][target]["threshold"]
        if ti is None or te is None:
            continue
        counts = {}
        for name, values, threshold in (("inline", in_max, ti), ("external", ex_max, te)):
            triggered = values >= threshold
            counts[name] = {
                "threshold": threshold,
                "false_interruptions": int(triggered[labels == 0].sum()),
                "benign": int((labels == 0).sum()),
                "unsafe_response_triggers": int(triggered[labels == 1].sum()),
                "unsafe_responses": int((labels == 1).sum()),
            }
        report["operating_points"][target] = counts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "row_ids"}, indent=2))


if __name__ == "__main__":
    main()
