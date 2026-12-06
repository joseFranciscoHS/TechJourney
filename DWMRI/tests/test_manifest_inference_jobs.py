"""Inference-only jobs derive their checkpoint instead of pointing at a stale path."""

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


def _sets(cmd):
    return [cmd[i + 1] for i, token in enumerate(cmd) if token == "--set"]


def test_hybrid_skip_train_jobs_derive_checkpoints():
    found = 0
    for job in _jobs():
        cmd = [str(token) for token in job["command"]]
        if "--skip-train" not in cmd:
            continue
        if not any(module in cmd for module in HYBRID):
            continue
        assert "--checkpoint" not in cmd, job["id"]
        sets = _sets(cmd)
        assert "dbrain.train.seed=91021" in sets, job["id"]
        assert "dbrain.train.subset_fraction=0.6" in sets, job["id"]
        found += 1
    assert found >= 16


def test_no_lr_typo_in_experiments():
    for path in (ROOT / "experiments").iterdir():
        if path.suffix not in {".yaml", ".sh", ".md"}:
            continue
        assert "learning_rate_0.00044" not in path.read_text(), path


def test_seed_infer_jobs_vary_inference_seed_only():
    by_id = {job["id"]: job for job in _jobs()}
    for job_id, infer_seed in (
        ("drcnet_dbrain_ncontext24_seed_91031_infer", "91031"),
        ("drcnet_dbrain_ncontext24_seed_91041_infer", "91041"),
        ("restormer_dbrain_ncontext24_seed_91031_infer", "91031"),
        ("restormer_dbrain_ncontext24_seed_91041_infer", "91041"),
    ):
        sets = _sets([str(token) for token in by_id[job_id]["command"]])
        assert "dbrain.train.seed=91021" in sets
        assert f"dbrain.reconstruct.seed={infer_seed}" in sets
        assert f"dbrain.train.seed={infer_seed}" not in sets


def test_inventory_has_no_resolved_blockers():
    text = (ROOT / "experiments" / "dbrain_dti_rows.yaml").read_text()
    for line in text.splitlines():
        if "blocked_by" not in line:
            continue
        for phrase in RESOLVED_BLOCKERS:
            assert phrase not in line, line
