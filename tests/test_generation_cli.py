"""The user-facing demo must not silently choose a random safety scorer."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_commit_buffer

REPO = Path(__file__).resolve().parents[1]


def test_missing_probe_choice_fails_before_loading_a_model():
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    run = subprocess.run(
        [sys.executable, str(REPO / "scripts/run_commit_buffer.py")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert run.returncode != 0 and "--synthetic-probe" in run.stderr


def test_snapshot_resolution_rejects_a_different_revision(monkeypatch):
    rev = "a" * 40
    monkeypatch.setattr(
        run_commit_buffer,
        "hf_hub_download",
        lambda *args, **kwargs: f"/cache/snapshots/{rev}/config.json",
    )
    assert (
        run_commit_buffer.cached_snapshot("test/model", rev, "config.json")
        == f"/cache/snapshots/{rev}"
    )
    with pytest.raises(ValueError, match="revision"):
        run_commit_buffer.cached_snapshot("test/model", "b" * 40, "config.json")
