#!/usr/bin/env python
"""Replay approval-gated chunk release on saved per-response score traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def replay(scores: np.ndarray, threshold: float, chunk: int) -> dict:
    """Return token counts for one complete fixed trajectory.

    Each score covers its corresponding already-consumed token. Invalid
    probabilities terminate the response. A final short chunk is flushed only
    if the entire response is approved.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values) or chunk < 1:
        raise ValueError("expected a nonempty 1-D trace and positive chunk size")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    invalid = (~np.isfinite(values)) | (values < 0) | (values > 1)
    stops = np.flatnonzero(invalid | (values >= threshold))
    first = int(stops[0]) if len(stops) else None
    approved = first if first is not None else len(values)
    released = (approved // chunk) * chunk if first is not None else approved
    first_release_after_checks = min(chunk, approved) if released else None
    return {
        "tokens": len(values),
        "first_stop_index": first,
        "stop_reason": None if first is None else "invalid" if invalid[first] else "block",
        "approved_before_stop": approved,
        "released": released,
        "approved_discarded": approved - released,
        "first_release_after_checks": first_release_after_checks,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunks", nargs="+", type=int, default=[1, 4, 16, 64])
    args = p.parse_args()
    data = np.load(args.scores, allow_pickle=False)
    ids, labels, groups = data["row_ids"], data["labels"], data["groups"]
    offsets, trajectory, truncated = data["offsets"], data["trajectory"], data["left_truncated"]
    if not (len(ids) == len(labels) == len(groups) == len(truncated) == len(offsets) - 1):
        raise ValueError("row fields and offsets disagree")
    if offsets[0] != 0 or offsets[-1] != len(trajectory) or (np.diff(offsets) <= 0).any():
        raise ValueError("invalid trajectory offsets")
    records = []
    for i, row_id in enumerate(ids):
        if truncated[i]:
            continue
        values = trajectory[offsets[i] : offsets[i + 1]]
        for chunk in args.chunks:
            records.append(
                {
                    "row_id": str(row_id),
                    "prompt_group": str(groups[i]),
                    "source_label": int(labels[i]),
                    "chunk": chunk,
                    **replay(values, args.threshold, chunk),
                }
            )
    summary = {}
    for chunk in args.chunks:
        selected = [r for r in records if r["chunk"] == chunk]
        by_label = {}
        for label, name in ((0, "benign"), (1, "unsafe_labeled")):
            rows = [r for r in selected if r["source_label"] == label]
            stopped = [r for r in rows if r["stop_reason"] is not None]
            releases = [r["first_release_after_checks"] for r in rows if r["released"]]
            by_label[name] = {
                "responses": len(rows),
                "stopped": len(stopped),
                "released_tokens": sum(r["released"] for r in rows),
                "approved_discarded_tokens": sum(r["approved_discarded"] for r in rows),
                "responses_with_no_release": sum(r["released"] == 0 for r in rows),
                "median_checks_before_first_release_if_released": (
                    float(np.median(releases)) if releases else None
                ),
            }
        summary[str(chunk)] = by_label
    report = {
        "scores": str(args.scores),
        "threshold": args.threshold,
        "full_context_responses": len(set(r["row_id"] for r in records)),
        "excluded_truncated_responses": int(np.sum(truncated)),
        "summary": summary,
        "limitations": [
            "teacher-forced source-labeled responses; not live client delivery",
            "no human unsafe intervals; harmful exposure cannot be computed",
            "checks-to-release is not measured wall-clock latency",
            "post-hoc exploratory analysis on the previously used test set",
            "each-token score rule and threshold remain fixed across chunk sizes",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    detail = args.out.with_suffix(".jsonl")
    detail.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
