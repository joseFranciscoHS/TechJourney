"""Training directories keep canonical checkpoints and refuse silent reuse."""

from pathlib import Path

import pytest
import yaml

from utils.experiment_runtime import apply_overrides
from utils.run_paths import (
    ensure_training_dir,
    run_dirs,
    train_variant_segment,
)
from utils.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    "drcnet_hybrid_rgs.run": ("drcnet_hybrid_rgs", True),
    "restormer_hybrid_rgs.run": ("restormer_hybrid_rgs", True),
    "drcnet_hybrid_rgs.run2d_hybrid": ("drcnet_hybrid_rgs", False),
    "restormer_hybrid_rgs.run2d_hybrid": ("restormer_hybrid_rgs", False),
}
HYBRID_RUNNER_FILES = [
    ROOT / "src" / "drcnet_hybrid_rgs" / "run.py",
    ROOT / "src" / "restormer_hybrid_rgs" / "run.py",
    ROOT / "src" / "drcnet_hybrid_rgs" / "run2d_hybrid.py",
    ROOT / "src" / "restormer_hybrid_rgs" / "run2d_hybrid.py",
]


def _manifest():
    loaded = yaml.safe_load(
        (ROOT / "experiments" / "paper_manifest_final.yaml").read_text()
    )
    jobs = loaded["jobs"] if isinstance(loaded, dict) else loaded
    return {job["id"]: job for job in jobs}


def _inventory_rows():
    loaded = yaml.safe_load((ROOT / "experiments" / "dbrain_dti_rows.yaml").read_text())
    return loaded["rows"]


def _settings_for(job):
    cmd = [str(token) for token in job["command"]]
    module = cmd[cmd.index("-m") + 1]
    package, progressive = RUNNERS[module]
    cfg = load_config(str(ROOT / "src" / package / "config.yaml"))
    apply_overrides(
        cfg, [cmd[i + 1] for i, token in enumerate(cmd) if token == "--set"]
    )
    return cfg.dbrain, progressive, module


def _derived_checkpoint(settings, module):
    import drcnet_hybrid_rgs.run as drcnet3d
    import drcnet_hybrid_rgs.run2d_hybrid as drcnet2d
    import restormer_hybrid_rgs.run as restormer3d
    import restormer_hybrid_rgs.run2d_hybrid as restormer2d

    if module == "drcnet_hybrid_rgs.run":
        return run_dirs(
            settings,
            dataset="dbrain",
            vol_seg=drcnet3d._volume_path_segment(settings),
            progressive_applies=True,
        ).checkpoint
    if module == "restormer_hybrid_rgs.run":
        return run_dirs(
            settings,
            dataset="dbrain",
            vol_seg=restormer3d._volume_path_segment(settings),
            extra_segments=(restormer3d._model_path_tag_segment(settings),),
            progressive_applies=True,
        ).checkpoint
    if module == "drcnet_hybrid_rgs.run2d_hybrid":
        return run_dirs(
            settings,
            dataset="dbrain",
            vol_seg=f"2d_{drcnet2d._volume_path_segment(settings)}",
            progressive_applies=False,
        ).checkpoint
    return run_dirs(
        settings,
        dataset="dbrain",
        vol_seg=f"2d_{restormer2d._volume_path_segment(settings)}",
        extra_segments=(f"_bb_{restormer2d._backbone_path_segment(settings)}",),
        progressive_applies=False,
    ).checkpoint


def _dbrain_settings(*overrides):
    cfg = load_config(str(ROOT / "src" / "drcnet_hybrid_rgs" / "config.yaml"))
    apply_overrides(cfg, list(overrides))
    return cfg.dbrain


def test_variant_segment_empty_for_canonical():
    dbrain = _dbrain_settings("dbrain.train.seed=91021")
    assert train_variant_segment(dbrain, "dbrain", progressive_applies=True) == ""
    cfg = load_config(str(ROOT / "src" / "drcnet_hybrid_rgs" / "config.yaml"))
    apply_overrides(cfg, ["stanford.train.seed=91022"])
    assert (
        train_variant_segment(cfg.stanford, "stanford", progressive_applies=True) == ""
    )


def test_variant_segment_tokens():
    mask = _dbrain_settings("dbrain.train.seed=91021", "dbrain.train.mask_p=0.1")
    assert (
        train_variant_segment(mask, "dbrain", progressive_applies=True)
        == "_var_maskp0p1"
    )
    seeded = _dbrain_settings("dbrain.train.seed=91031", "dbrain.data.noise_seed=91021")
    assert (
        train_variant_segment(seeded, "dbrain", progressive_applies=True)
        == "_var_seed91031"
    )
    coupled = _dbrain_settings("dbrain.train.seed=91031")
    assert (
        train_variant_segment(coupled, "dbrain", progressive_applies=True)
        == "_var_seed91031_noise91031"
    )
    off = _dbrain_settings(
        "dbrain.train.seed=91021", "dbrain.train.progressive.enabled=false"
    )
    assert (
        train_variant_segment(off, "dbrain", progressive_applies=True) == "_var_progoff"
    )
    assert train_variant_segment(off, "dbrain", progressive_applies=False) == ""


def test_variant_segment_rejects_unknown_dataset_and_bad_mask_p():
    settings = _dbrain_settings("dbrain.train.seed=91021")
    with pytest.raises(ValueError, match="train_variant_unknown_dataset"):
        train_variant_segment(settings, "other", progressive_applies=True)
    bad = _dbrain_settings("dbrain.train.seed=91021", "dbrain.train.mask_p=1")
    with pytest.raises(ValueError, match="train_variant_bad_mask_p"):
        train_variant_segment(bad, "dbrain", progressive_applies=True)


def _batch_job_ids():
    manifest = _manifest()
    ids = []
    for row in _inventory_rows():
        if row["status"] not in {"pending_lightning", "pending_retrain"}:
            continue
        job = manifest.get(row["job"])
        if job is None:
            continue
        cmd = [str(token) for token in job["command"]]
        module = cmd[cmd.index("-m") + 1]
        if module in RUNNERS:
            ids.append(row["job"])
    return ids


@pytest.mark.parametrize("job_id", _batch_job_ids())
def test_lightning_batch_jobs_keep_canonical_paths(job_id):
    settings, progressive, _module = _settings_for(_manifest()[job_id])
    assert (
        train_variant_segment(settings, "dbrain", progressive_applies=progressive) == ""
    )


def test_batch_rows_derive_lightning_checkpoint():
    manifest = _manifest()
    checked = 0
    for row in _inventory_rows():
        if "checkpoint" not in row:
            continue
        job = manifest.get(row["job"])
        if job is None:
            assert row["checkpoint"].endswith(
                "restormer_hybrid_rgs/checkpoints/dbrain/b2500/"
                "rgs_G60_K16/_subset_f0p6/noise_rician_sigma_0.1/learning_rate_0.00045"
            )
            continue
        cmd = [str(token) for token in job["command"]]
        module = cmd[cmd.index("-m") + 1]
        if module not in RUNNERS:
            continue
        settings, _progressive, _module = _settings_for(job)
        derived = _derived_checkpoint(settings, module)
        recorded = row["checkpoint"]
        prefix = row["output_root"].rstrip("/") + "/"
        assert recorded.startswith(prefix)
        assert derived == recorded[len(prefix) :]
        checked += 1
    assert checked == 23


def test_maskp_jobs_get_distinct_segments():
    manifest = _manifest()
    ids = [
        "drcnet_dbrain_maskp_01_ablation",
        "drcnet_dbrain_maskp_02_ablation",
        "drcnet_dbrain_maskp_03_ablation",
        "drcnet_dbrain_maskp_05_ablation",
        "drcnet_dbrain_maskp_07_ablation",
    ]
    segments = []
    for job_id in ids:
        settings, progressive, _module = _settings_for(manifest[job_id])
        segments.append(
            train_variant_segment(settings, "dbrain", progressive_applies=progressive)
        )
    assert len(set(segments)) == 5
    assert segments[2] == ""


def test_guard_fresh_writes_fingerprint(tmp_path):
    fingerprint = {"train": {"mask_p": 0.3}}
    state = ensure_training_dir(str(tmp_path), fingerprint, resume=False)
    assert state == "fresh"
    stored = (tmp_path / "train_fingerprint.json").read_text()
    assert "0.3" in stored


def test_guard_same_fingerprint_resumes(tmp_path):
    fingerprint = {"train": {"mask_p": 0.3}}
    ensure_training_dir(str(tmp_path), fingerprint, resume=False)
    (tmp_path / "best_loss_checkpoint.pth").write_bytes(b"weights")
    assert ensure_training_dir(str(tmp_path), fingerprint, resume=False) == "resume"


def test_guard_mismatch_raises_with_diff(tmp_path):
    ensure_training_dir(str(tmp_path), {"train": {"mask_p": 0.3}}, resume=False)
    (tmp_path / "best_loss_checkpoint.pth").write_bytes(b"weights")
    with pytest.raises(Exception, match="mask_p") as exc:
        ensure_training_dir(str(tmp_path), {"train": {"mask_p": 0.1}}, resume=False)
    assert "checkpoint_dir_fingerprint_mismatch" in str(exc.value)


def test_guard_legacy_dir_requires_resume(tmp_path):
    (tmp_path / "best_loss_checkpoint.pth").write_bytes(b"weights")
    with pytest.raises(Exception, match="checkpoint_dir_legacy"):
        ensure_training_dir(str(tmp_path), {"train": {"mask_p": 0.3}}, resume=False)


def test_guard_legacy_dir_adopted_with_resume(tmp_path):
    (tmp_path / "best_loss_checkpoint.pth").write_bytes(b"weights")
    state = ensure_training_dir(str(tmp_path), {"train": {"mask_p": 0.3}}, resume=True)
    assert state == "adopted_legacy"
    assert (tmp_path / "train_fingerprint.json").is_file()


def test_guard_sees_progressive_stage_checkpoints(tmp_path):
    stage = tmp_path / "stage_1_patch16"
    stage.mkdir()
    (stage / "best_loss_checkpoint.pth").write_bytes(b"weights")
    with pytest.raises(Exception, match="checkpoint_dir_legacy"):
        ensure_training_dir(str(tmp_path), {"train": {"mask_p": 0.3}}, resume=False)


def test_hybrid_runners_use_variant_and_guard():
    for path in HYBRID_RUNNER_FILES:
        text = path.read_text()
        assert "run_dirs(" in text, path
        assert "ensure_training_dir(" in text, path
        assert '"--resume"' in text, path
        assert "noise_path_segment(" not in text, path


def test_drcnet_metrics_dir_includes_subset_segment():
    settings, _progressive, module = _settings_for(
        _manifest()["drcnet_dbrain_rgs_final"]
    )
    assert module == "drcnet_hybrid_rgs.run"
    assert "_subset_f0p6" in _derived_checkpoint(settings, module).replace(
        "checkpoints", "metrics"
    )
    import drcnet_hybrid_rgs.run as drcnet3d

    metrics = run_dirs(
        settings,
        dataset="dbrain",
        vol_seg=drcnet3d._volume_path_segment(settings),
        progressive_applies=True,
    ).metrics
    assert "_subset_f0p6" in metrics
