"""The Lightning stage script stays runnable and keeps post on the batch rows."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "tier0b_lightning.sh"


def test_bash_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_stages_present():
    text = SCRIPT.read_text()
    for stage in ("preflight", "smoke", "infer", "retrain", "seeds", "post"):
        assert stage in text


def test_post_limits_rows_and_root():
    text = SCRIPT.read_text()
    assert "--root ." in text
    assert "promoted_rows.txt" in text
    assert "--rows" in text


def test_waves_resume():
    text = SCRIPT.read_text()
    assert "--resume" in text
    assert "--retry-failed" in text
    assert "--fail-fast" in text
