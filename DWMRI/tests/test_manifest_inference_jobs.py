"""The paper manifest has no hybrid inference-only jobs."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HYBRID = {
    "drcnet_hybrid_rgs.run",
    "restormer_hybrid_rgs.run",
    "drcnet_hybrid_rgs.run2d_hybrid",
    "restormer_hybrid_rgs.run2d_hybrid",
}
RESOLVED_BLOCKERS = (
    "seeded RGS inference",
    "checkpoint fallback",
    "Plain-CNN-2D TypeError",
    "clean supervised targets",
    "FiLM q_t from corrected gradient table",
    "n_preds=12",
)


def _jobs():
    loaded = yaml.safe_load(
        (ROOT / "experiments" / "paper_manifest_final.yaml").read_text()
    )
    jobs = loaded["jobs"] if isinstance(loaded, dict) else loaded
    return jobs


def test_manifest_has_no_hybrid_inference_jobs():
    found = []
    for job in _jobs():
        cmd = [str(token) for token in job["command"]]
        if "--skip-train" not in cmd:
            continue
        if any(module in cmd for module in HYBRID):
            found.append(job["id"])
    assert found == []


def test_no_lr_typo_in_experiments():
    for path in (ROOT / "experiments").iterdir():
        if path.suffix not in {".yaml", ".sh", ".md"}:
            continue
        assert "learning_rate_0.00044" not in path.read_text(), path


def test_inventory_has_no_resolved_blockers():
    text = (ROOT / "experiments" / "dbrain_dti_rows.yaml").read_text()
    for line in text.splitlines():
        if "blocked_by" not in line:
            continue
        for phrase in RESOLVED_BLOCKERS:
            assert phrase not in line, line
