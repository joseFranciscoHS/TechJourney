"""Every D-Brain table row uses 192 inference passes and exports before metrics."""

from pathlib import Path

import pytest
import yaml
from munch import munchify

from paper_eval.tier0b_batch import (
    EXPECTED_PASSES,
    HYBRID_MODULES,
    effective_settings,
    load_manifest_jobs,
    module_of,
    passes_per_volume,
    set_items,
)

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = [
    "drcnet_hybrid_rgs/run.py",
    "restormer_hybrid_rgs/run.py",
    "drcnet_hybrid_rgs/run2d_hybrid.py",
    "restormer_hybrid_rgs/run2d_hybrid.py",
]


@pytest.mark.parametrize("rel", RUNNERS)
def test_hybrid_runners_export_before_metrics(rel):
    text = (ROOT / "src" / rel).read_text()
    assert "maybe_export_denoised(" in text, rel
    assert text.index("maybe_export_denoised(") < text.index(
        "evaluate_image_canonical("
    ), rel


@pytest.mark.parametrize("rel", RUNNERS)
def test_hybrid_runners_validate_supervised(rel):
    text = (ROOT / "src" / rel).read_text()
    assert "validate_supervised_settings(" in text, rel


def _settings(mode, objective, n_ctx, n_preds):
    return munchify(
        {
            "data": {"shell_sampling_mode": mode},
            "train": {"objective_mode": objective},
            "reconstruct": {"n_context_samples": n_ctx, "n_preds": n_preds},
        }
    )


def test_passes_per_volume_formula():
    assert passes_per_volume(_settings("rgs", "hybrid", 16, 12)) == 192
    assert passes_per_volume(_settings("rgs", "angular", 192, 1)) == 192
    assert passes_per_volume(_settings("rgs", "spatial", 1, 192)) == 192
    assert passes_per_volume(_settings("sequential", "hybrid", 16, 192)) == 192


def _table_jobs():
    inv = yaml.safe_load((ROOT / "experiments" / "dbrain_dti_rows.yaml").read_text())
    jobs = load_manifest_jobs(ROOT / "experiments" / "paper_manifest_final.yaml")
    selected = []
    for row in inv["rows"]:
        job = jobs.get(row["job"])
        if job is None:
            continue
        cmd = [str(token) for token in job["command"]]
        if "-m" not in cmd or module_of(cmd) not in HYBRID_MODULES:
            continue
        selected.append((row["id"], cmd))
    return selected


def test_table_job_count():
    assert len(_table_jobs()) == 28


@pytest.mark.parametrize("row_id,cmd", _table_jobs())
def test_every_dti_row_job_runs_192_passes(row_id, cmd):
    settings = effective_settings(cmd, ROOT / "src")
    assert passes_per_volume(settings) == EXPECTED_PASSES, row_id
    if int(settings.reconstruct.n_preds) > 12:
        assert int(settings.reconstruct.pred_chunk_size) == 12, row_id


def test_restormer_large_job_matches_script():
    jobs = load_manifest_jobs(ROOT / "experiments" / "paper_manifest_final.yaml")
    sets = set_items(jobs["restormer_dbrain_3d_large2M_k16"]["command"])
    assert "dbrain.model.dim=24" in sets
    assert "dbrain.model.num_blocks=[2,4,10]" in sets
    assert "dbrain.model.heads=[1,2,4]" in sets
    stages = next(
        item for item in sets if item.startswith("dbrain.train.progressive.stages=")
    )
    assert '"batch_size":24' in stages
    assert '"batch_size":64' in stages
    script = (ROOT / "experiments" / "rerun_k16_restormer3d_large.sh").read_text()
    assert "dbrain.model.dim=24" in script
    assert "[2,4,10]" in script
    assert "[1,2,4]" in script


def test_restormer2d_script_uses_npreds_12():
    text = (ROOT / "experiments" / "rerun_k16_restormer2d_ablation.sh").read_text()
    assert "n_preds=5" not in text
    assert text.count("n_preds=12") >= 2
