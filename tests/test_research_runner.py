"""Exercise the runner's on-disk contract through the real CLI."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts/research_runner.py"


def run(config_path, output):
    return subprocess.run(
        [sys.executable, str(RUNNER), "--config", str(config_path), "--output", str(output)],
        capture_output=True,
        text=True,
    )


def test_failed_stage_is_recorded_and_existing_output_is_not_reused(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_paths": ["scripts/check_release_order.py"],
                "inputs": {},
                "stages": [{"name": "fail", "argv": ["{python}", "-c", "raise SystemExit(7)"]}],
            }
        )
    )
    output = tmp_path / "run"
    assert run(config_path, output).returncode != 0
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and status["stages"][0]["exit_code"] == 7
    before = (output / "status.json").read_bytes()
    assert run(config_path, output).returncode != 0
    assert (output / "status.json").read_bytes() == before


def test_input_mismatch_and_source_mutation_fail_closed(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("original")
    config = {
        "schema_version": 1,
        "source_paths": ["scripts/check_release_order.py"],
        "inputs": {"sample": {"path": str(source), "sha256": "0" * 64}},
        "stages": [],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    assert run(config_path, tmp_path / "bad-input").returncode != 0
    status = json.loads((tmp_path / "bad-input/status.json").read_text())
    assert status["status"] == "failed" and "hash mismatch" in status["error"]
    config["inputs"]["sample"]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    config["stages"] = [
        {
            "name": "mutate",
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('scripts/check_release_order.py').write_text('changed')",
            ],
        }
    ]
    config_path.write_text(json.dumps(config))
    assert run(config_path, tmp_path / "bad-source").returncode != 0
    status = json.loads((tmp_path / "bad-source/status.json").read_text())
    assert status["status"] == "failed" and "changed the frozen source" in status["error"]
