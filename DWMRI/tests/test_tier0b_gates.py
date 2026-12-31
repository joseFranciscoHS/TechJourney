"""Gates for Tier 0b waves: protocol, seed, arrays, and the last registry line."""

import ast
import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from paper_eval.dbrain_dti_rows import Reference, load_inventory, load_reference
from paper_eval.paper_tables import DIMENSIONS
from paper_eval.tier0b_batch import EXPECTED_PASSES, NOISE_SEED, REPLICATE_SEEDS
from paper_eval.tier0b_gates import (
    BIAS_ARMS,
    BIAS_REFERENCES,
    ROI_VOXELS,
    _hybrid_array_candidates,
    build_bias,
    build_ssimsplit,
    check_array,
    check_directions,
    check_driver_jobs,
    check_hybrid_entry,
    check_mds2s,
    check_seed_settings,
    check_supervised_gap,
    check_tgz,
    expected_passes,
    intensity_bias,
    load_registry,
    main,
    nonpositive_share,
    published_metrics,
    seed_from_job_id,
    ssim_mask_split,
)
from utils.data import invert_normalization
from utils.metrics import ssim_cropped

ROOT = Path(__file__).resolve().parents[1]
GATES = ROOT / "src" / "paper_eval" / "tier0b_gates.py"
CKPT = Path("/x/best_loss_checkpoint.pth")


def _entry(**over):
    entry = {
        "job_id": "drcnet_rgs_k16_s010",
        "status": "success",
        "sampling_mode": "rgs",
        "objective_mode": "hybrid",
        "sampling_config": {"window_policy": "sliding_last_target"},
        "inference_config": {
            "n_context_samples": 16,
            "n_preds": 12,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
        "train_config": {"noise_seed": NOISE_SEED, "mask_p": 0.3},
        "checkpoint": {"path": str(CKPT)},
        "quality_metrics_roi": {"psnr": 26.5},
        "image_metrics": {
            "image_protocol_version": 2,
            "primary_postprocess": "clip",
            "roi_voxels": ROI_VOXELS,
        },
        "dti_metrics": {"dti_protocol_version": 2, "dti_roi_voxels": ROI_VOXELS},
        "duration_s": 3600.0,
    }
    entry.update(over)
    return entry


def _row(row_id="drcnet_rgs_k16_s010", sigma=0.10):
    return {"id": row_id, "sigma": sigma}


def _check(entry, **kw):
    defaults = dict(smoke=False, inventory_ckpt=CKPT, roi_voxels=ROI_VOXELS)
    defaults.update(kw)
    return check_hybrid_entry(
        entry, _row(entry["job_id"].removesuffix("__smoke")), **defaults
    )


def _levels(checks, level):
    return [item for item in checks if item.level == level]


def test_registry_last_line_wins(tmp_path):
    path = tmp_path / "registry.jsonl"
    failed = _entry(status="failed")
    success = _entry(status="success")
    path.write_text(
        json.dumps(failed) + "\n" + json.dumps(success) + "\n", encoding="utf-8"
    )
    loaded = load_registry(path)
    assert loaded["drcnet_rgs_k16_s010"]["status"] == "success"


def test_expected_passes_rules():
    assert expected_passes(_entry()) == EXPECTED_PASSES
    sequential = _entry(
        sampling_mode="sequential",
        inference_config={
            "n_context_samples": 16,
            "n_preds": EXPECTED_PASSES,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
    )
    assert expected_passes(sequential) == EXPECTED_PASSES
    angular = _entry(
        objective_mode="angular",
        inference_config={
            "n_context_samples": EXPECTED_PASSES,
            "n_preds": 1,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
    )
    assert expected_passes(angular) == EXPECTED_PASSES
    spatial = _entry(
        objective_mode="spatial",
        inference_config={
            "n_context_samples": 1,
            "n_preds": EXPECTED_PASSES,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
    )
    assert expected_passes(spatial) == EXPECTED_PASSES


def test_expected_passes_missing_objective_mode_is_hybrid():
    entry = _entry()
    del entry["objective_mode"]
    assert expected_passes(entry) == EXPECTED_PASSES
    smoke = _entry(
        inference_config={
            "n_context_samples": 1,
            "n_preds": 1,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        }
    )
    assert expected_passes(smoke) == 1


def test_good_hybrid_entry_passes():
    checks = _check(_entry())
    assert _levels(checks, "FAIL") == []
    assert _levels(checks, "WARN") == []


def test_protocol_v1_fails():
    entry = _entry()
    entry["image_metrics"] = {**entry["image_metrics"], "image_protocol_version": 1}
    names = {item.name for item in _levels(_check(entry), "FAIL")}
    assert "image_protocol" in names


def test_roi_voxels_mismatch_fails():
    entry = _entry()
    entry["dti_metrics"] = {**entry["dti_metrics"], "dti_roi_voxels": 506000}
    names = {item.name for item in _levels(_check(entry), "FAIL")}
    assert "roi_voxels" in names


def test_sequential_without_clamped_policy_fails():
    entry = _entry(
        job_id="drcnet_seq_k16",
        sampling_mode="sequential",
        sampling_config={},
        inference_config={
            "n_context_samples": 16,
            "n_preds": EXPECTED_PASSES,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
        quality_metrics_roi={"psnr": 24.0},
    )
    names = {item.name for item in _levels(_check(entry), "FAIL")}
    assert "window_policy" in names


def test_noise_seed_91022_fails():
    entry = _entry()
    entry["train_config"] = {**entry["train_config"], "noise_seed": 91022}
    names = {item.name for item in _levels(_check(entry), "FAIL")}
    assert "noise_seed" in names


def test_checkpoint_path_must_match_inventory():
    entry = _entry(checkpoint={"path": "/other/best_loss_checkpoint.pth"})
    names = {item.name for item in _levels(_check(entry), "FAIL")}
    assert "checkpoint" in names


def test_anchor_below_noisy_fails_other_rows_warn():
    anchor = _entry(quality_metrics_roi={"psnr": 19.9})
    anchor_fail = {item.name for item in _levels(_check(anchor), "FAIL")}
    assert "anchor_psnr" in anchor_fail
    other = _entry(job_id="drcnet_rgs_k5", quality_metrics_roi={"psnr": 19.9})
    other_checks = _check(other)
    assert _levels(other_checks, "FAIL") == []
    assert _levels(other_checks, "WARN")


def test_legacy_band():
    high = _entry(quality_metrics_roi={"psnr": 26.93 + 3.5})
    assert any(item.name == "legacy_band" for item in _levels(_check(high), "WARN"))
    near = _entry(quality_metrics_roi={"psnr": 26.93 + 2.9})
    assert _levels(_check(near), "WARN") == []
    assert _levels(_check(near), "FAIL") == []


def _supervised_entry(**over):
    entry = _entry(
        job_id="drcnet_supervised_s010",
        regime="supervised",
        inference_config={
            "n_context_samples": EXPECTED_PASSES,
            "n_preds": 1,
            "seed": NOISE_SEED,
            "mask_p": 0.0,
        },
        train_config={"noise_seed": NOISE_SEED, "mask_p": 0.3},
    )
    entry.update(over)
    return entry


def test_supervised_train_mask_p_is_ignored():
    checks = check_hybrid_entry(
        _supervised_entry(),
        _row("drcnet_supervised_s010"),
        smoke=False,
        inventory_ckpt=None,
        roi_voxels=ROI_VOXELS,
    )
    assert not [
        item
        for item in _levels(checks, "FAIL")
        if item.name in {"mask_p", "supervised_setup"}
    ]


def test_supervised_requires_regime():
    checks = check_hybrid_entry(
        _supervised_entry(regime="self_supervised"),
        _row("drcnet_supervised_s010"),
        smoke=False,
        inventory_ckpt=None,
        roi_voxels=ROI_VOXELS,
    )
    assert any(
        item.level == "FAIL" and item.name == "supervised_setup" for item in checks
    )


def test_supervised_inference_mask_must_be_zero():
    checks = check_hybrid_entry(
        _supervised_entry(
            inference_config={
                "n_context_samples": EXPECTED_PASSES,
                "n_preds": 1,
                "seed": NOISE_SEED,
                "mask_p": 0.3,
            }
        ),
        _row("drcnet_supervised_s010"),
        smoke=False,
        inventory_ckpt=None,
        roi_voxels=ROI_VOXELS,
    )
    assert any(
        item.level == "FAIL" and item.name == "supervised_setup" for item in checks
    )


def test_supervised_below_selfsup_warns():
    checks = check_supervised_gap("drcnet_supervised_s010", 25.0, 26.9)
    assert any(
        item.level == "WARN" and item.name == "supervised_gap" for item in checks
    )


def test_mds2s_exit0_without_array_fails(tmp_path):
    state = {"jobs": {"mds2s_s010": {"status": "succeeded"}}}
    checks = check_mds2s(tmp_path, state, sigma=0.1)
    assert any(item.level == "FAIL" and "array" in item.name for item in checks)


def test_missing_or_failed_driver_job_fails():
    checks = check_driver_jobs({"jobs": {"a": {"status": "failed"}}}, ["a", "b"])
    failed = {item.row for item in checks if item.level == "FAIL"}
    assert failed == {"a", "b"}


def _tiny_ref():
    shape = (4, 4, 3, 5)
    gt = np.ones(shape, dtype=np.float64)
    params = np.tile(np.array([[0.0, 1.0]]), (5, 1))
    return Reference(
        gt_fov01=np.ones((4, 4, 4, 5), dtype=np.float64),
        gt_full01=gt,
        gt_phys_b0=invert_normalization(gt[..., :2], params[:2]),
        norm_params=params,
        bvals=np.zeros(5),
        bvecs=np.zeros((5, 3)),
        nb0=2,
        crop=(4, 4, 3),
        roi_threshold=0.02,
        n_roi=1,
    )


def test_check_array_shape_nan_b0(tmp_path):
    ref = _tiny_ref()
    bad_shape = tmp_path / "shape.npy"
    np.save(bad_shape, np.zeros((2, 2, 2, 2)))
    assert any(
        item.name == "array_shape" and item.level == "FAIL"
        for item in check_array(bad_shape, ref, row="shape")
    )
    nan_path = tmp_path / "nan.npy"
    nan_vol = np.zeros(ref.gt_full01.shape)
    nan_vol[0, 0, 0, 0] = np.nan
    np.save(nan_path, nan_vol)
    assert any(
        item.name == "array_finite" and item.level == "FAIL"
        for item in check_array(nan_path, ref, row="nan")
    )
    b0_path = tmp_path / "b0.npy"
    b0_vol = np.zeros(ref.gt_full01.shape)
    b0_vol[..., : ref.nb0] = ref.gt_phys_b0 + 1e-2
    np.save(b0_path, b0_vol)
    assert any(
        item.name == "array_b0" and item.level == "FAIL"
        for item in check_array(b0_path, ref, row="b0")
    )
    good = tmp_path / "good.npy"
    good_vol = np.ones(ref.gt_full01.shape)
    good_vol[..., : ref.nb0] = ref.gt_phys_b0
    for grad in range(ref.gt_full01.shape[-1] - ref.nb0):
        good_vol[..., ref.nb0 + grad] = 0.90 + 0.01 * grad
    np.save(good, good_vol)
    assert all(item.level != "FAIL" for item in check_array(good, ref, row="good"))


def test_good_arm_passes():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.2, 0.8, (12, 12, 8, 10))
    roi = np.ones(gt.shape[:3], bool)
    arm = gt + 0.05 * rng.standard_normal(gt.shape)
    assert [c.level for c in check_directions(arm, gt, roi, row="x")] == ["PASS"]


def test_copied_direction_fails():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.2, 0.8, (12, 12, 8, 10))
    roi = np.ones(gt.shape[:3], bool)
    arm = gt + 0.05 * rng.standard_normal(gt.shape)
    assert [c.level for c in check_directions(arm, gt, roi, row="x")] == ["PASS"]
    arm[..., 9] = arm[..., 8]
    names = {c.name for c in check_directions(arm, gt, roi, row="x")}
    assert names == {"duplicate_volume", "direction_outlier"}


def test_nonpositive_share():
    dwi01 = np.ones((2, 2, 1, 3))
    dwi01[1, 1, 0, 1] = 0.0
    roi = np.ones((2, 2, 1), bool)
    md_error = np.array([[[1.0], [1.0]], [[1.0], [3.0]]])
    assert nonpositive_share(dwi01, md_error, roi) == (1, 0.5)


def test_seed_replicate_arrays_are_found(tmp_path):
    row_id = "drcnet_seq_k16_seed91031"
    path = (
        tmp_path
        / "tmp"
        / "tier0b"
        / "seeds"
        / "arrays"
        / row_id
        / f"denoised_{row_id}.npy"
    )
    path.parent.mkdir(parents=True)
    np.save(path, np.zeros((1,)))
    candidates = _hybrid_array_candidates(tmp_path, row_id)
    assert path in candidates
    assert any(item.is_file() for item in candidates)


def test_seed_job_id_keeps_the_training_seed():
    assert seed_from_job_id("drcnet_seq_k16_seed91031") == 91031
    entry = _entry(
        job_id="drcnet_seq_k16_seed91031",
        train_config={"noise_seed": NOISE_SEED, "mask_p": 0.3, "seed": 91021},
        inference_config={
            "n_context_samples": 16,
            "n_preds": 12,
            "seed": NOISE_SEED,
            "mask_p": 0.3,
        },
        variant_segment="_var_seed91031",
    )
    names = {item.name for item in check_seed_settings(entry, entry["job_id"])}
    assert names == {"train_seed"}
    entry["train_config"]["seed"] = 91031
    assert check_seed_settings(entry, entry["job_id"]) == []


def test_audit_report_covers_every_row():
    report = json.loads(
        (ROOT / "experiments" / "tier0b_results" / "direction_audit.json").read_text()
    )
    table_ids = [
        line.split(",", 1)[0]
        for line in (ROOT / "experiments" / "tier0b_results" / "dbrain_v2_table.csv")
        .read_text()
        .splitlines()[1:]
        if line
    ]
    assert [row["id"] for row in report["rows"]] == table_ids
    assert report["n_rows"] == 45
    assert report["n_fail"] == 0
    assert all(row["level"] != "FAIL" for row in report["rows"])


def _tar(path: Path, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    with tarfile.open(path, "w:gz") as tar:
        tar.addfile(info, io.BytesIO(payload))


def test_tgz_with_npy_fails(tmp_path):
    bad = tmp_path / "bad.tgz"
    _tar(bad, "arrays/x.npy", b"abc")
    assert any(item.level == "FAIL" for item in check_tgz(bad))
    good = tmp_path / "good.tgz"
    _tar(good, "gates/smoke.json", b"{}")
    assert all(item.level != "FAIL" for item in check_tgz(good))


def _checkerboard(shape):
    return np.where(
        np.indices(shape).sum(axis=0) % 2, 0.1, -0.1
    )  # zero mean, even axes


@pytest.mark.parametrize("offset", [0.05, -0.05])
def test_intensity_bias_splits_mse(offset):
    gt = np.full((4, 4, 2, 6), 0.5)
    got = intensity_bias(
        gt + offset + _checkerboard(gt.shape), gt, np.ones((4, 4, 2), bool)
    )
    assert got["bias"] == pytest.approx(offset, abs=1e-9)
    assert got["mse_roi"] == pytest.approx(0.05**2 + 0.1**2, abs=1e-9)
    assert got["bias_share"] == pytest.approx(0.2, abs=1e-9)


def test_intensity_bias_uses_clip_and_roi():
    gt = np.full((4, 4, 2, 6), 0.5)
    gt[0, 0, 0, 0] = 1.0
    roi = np.ones((4, 4, 2), bool)
    roi[3, 3, 1] = False
    arm = gt + 0.05
    arm[0, 0, 0, 0] = 1.5  # clips to 1.0: no error there
    arm[3, 3, 1] = 9.0  # outside the ROI
    n = int(roi.sum()) * 6
    assert intensity_bias(arm, gt, roi)["bias"] == pytest.approx(0.05 * (n - 1) / n)


def test_intensity_bias_rejects_other_layouts():
    gt = np.full((4, 4, 2, 6), 0.5)
    roi = np.ones((4, 4, 2), bool)
    with pytest.raises(ValueError, match="bias_shape_mismatch"):
        intensity_bias(np.transpose(gt, (2, 3, 0, 1)), gt, roi)
    with pytest.raises(ValueError, match="bias_shape_mismatch"):
        intensity_bias(gt, gt, np.ones((4, 4, 2, 6), bool))


def test_published_metrics_reads_clip():
    table = {
        "drcnet_rgs_k16_s010": {
            "psnr_roi": "26.16",
            "ssim_roi": "0.486",
            "fa_mae": "0.036",
        }
    }
    registry = {
        "drcnet_seq_k16_seed91031": {
            "image_metrics": {
                "variants": {
                    "clip": {"roi": {"psnr": 24.64, "ssim": 0.48}},
                    "rescale_per_volume": {"roi": {"psnr": 26.0, "ssim": 0.50}},
                }
            },
            "dti_metrics": {"fa_mae": 0.043},
        }
    }
    assert published_metrics("drcnet_rgs_k16_s010", table, registry) == {
        "psnr_roi": 26.16,
        "ssim_roi": 0.486,
        "fa_mae": 0.036,
    }
    got = published_metrics("drcnet_seq_k16_seed91031", table, registry)
    assert got == {"psnr_roi": 24.64, "ssim_roi": 0.48, "fa_mae": 0.043}


def test_bias_stage_flags_a_wrong_array(tmp_path, monkeypatch):
    gt = np.full((4, 4, 2, 6), 0.5, dtype=np.float64)
    gt_full = np.concatenate([np.full((4, 4, 2, 2), 0.8), gt], axis=-1)
    roi = np.ones((4, 4, 2), bool)
    arm = gt + 0.05
    psnr = intensity_bias(arm, gt, roi)["psnr_roi"]

    class Ref:
        gt_full01 = gt_full
        nb0 = 2
        roi_threshold = 0.02

    table_ids = list(BIAS_REFERENCES) + [base for _, _, base in BIAS_ARMS]
    table_rows = [
        {
            "id": row_id,
            "psnr_roi": str(psnr + (0.01 if row_id == "p2s_s010" else 0.0)),
            "ssim_roi": "0.5",
            "fa_mae": "0.04",
        }
        for row_id in table_ids
    ]
    registry = {
        f"{base}_seed{seed}": {
            "image_metrics": {
                "variants": {"clip": {"roi": {"psnr": psnr, "ssim": 0.5}}}
            },
            "dti_metrics": {"fa_mae": 0.04},
        }
        for _, _, base in BIAS_ARMS
        for seed in REPLICATE_SEEDS
    }
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_inventory",
        lambda path: {"reference": {"roi_voxels": int(roi.sum())}},
    )
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_reference", lambda cfg, root: Ref()
    )
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_audit_dwi01",
        lambda row_id, sigma, root, ref, ref_cfg: arm,
    )
    monkeypatch.setattr("paper_eval.tier0b_gates._table_rows", lambda root: table_rows)
    monkeypatch.setattr("paper_eval.tier0b_gates.load_registry", lambda path: registry)
    payload = build_bias(tmp_path, tmp_path)
    failed = [item for item in payload["checks"] if item["level"] == "FAIL"]
    assert [item["row"] for item in failed] == ["p2s_s010"]
    assert payload["counts"]["FAIL"] == 1
    assert payload["counts"]["PASS"] == 16
    report = json.loads((tmp_path / "intensity_bias.json").read_text(encoding="utf-8"))
    assert len(report["runs"]) == 12
    assert len(report["references"]) == 5


MEASURED_BIAS = {  # read-only run of 2026-12-30
    "noisy_s010": 0.0233,
    "drcnet_rgs_k16_s010": 0.0233,
    "drcnet_seq_k16": 0.0231,
    "restormer_rgs_k16_s010": 0.0326,
    "restormer_seq_k16": 0.0332,
    "restormer_rgs_k16_s010_seed91031": 0.0272,
    "restormer_rgs_k16_s010_seed91041": 0.0653,
}


def test_versioned_bias_report():
    path = ROOT / "experiments" / "tier0b_results" / "intensity_bias.json"
    if not path.is_file():
        raise AssertionError("intensity_bias.json is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    table = {
        row["id"]: row
        for row in csv.DictReader(
            (ROOT / "experiments" / "tier0b_results" / "dbrain_v2_table.csv").open(
                encoding="utf-8"
            )
        )
    }
    registry = load_registry(
        ROOT / "experiments" / "tier0b_results" / "seed_registry.jsonl"
    )
    runs = report["runs"]
    refs = report["references"]
    assert len(runs) == 12
    assert len(refs) == 5
    assert report["roi_voxels"] == ROI_VOXELS
    keys = {(row["backbone"], row["sampling"], int(row["seed"])) for row in runs}
    assert keys == {
        (backbone, sampling, seed)
        for backbone, sampling, _ in BIAS_ARMS
        for seed in (NOISE_SEED, *REPLICATE_SEEDS)
    }
    floor = report["noise_floor_bias"]
    assert floor == pytest.approx(refs[0]["bias"], abs=1e-12)
    by_id = {row["id"]: row for row in refs + runs}
    for row in refs + runs:
        want = published_metrics(row["id"], table, registry)
        assert row["psnr_roi"] == pytest.approx(want["psnr_roi"], abs=1e-12)
        assert row["ssim_roi"] == pytest.approx(want["ssim_roi"], abs=1e-12)
        assert row["fa_mae"] == pytest.approx(want["fa_mae"], abs=1e-12)
        assert row["excess_bias"] == pytest.approx(row["bias"] - floor, abs=1e-12)
    for row_id, bias in MEASURED_BIAS.items():
        assert by_id[row_id]["bias"] == pytest.approx(bias, abs=1e-4)


def _two_slabs():
    """The ROI bounding box is the full volume; the middle slab is background."""
    rng = np.random.default_rng(0)
    roi = np.ones((30, 16, 16), bool)
    roi[10:20] = False
    gt = rng.uniform(0.3, 1.0, (30, 16, 16, 6)) * roi[..., None]
    return gt, roi, rng.uniform(0.0, 0.2, gt.shape)


def test_ssim_split_matches_published_crop():
    gt, roi, noise = _two_slabs()
    arm = gt + noise  # some values exceed 1.0, so clip matters
    got = ssim_mask_split(arm, gt, roi)
    want = ssim_cropped(gt, np.clip(arm, 0.0, 1.0), roi)
    n_in, n_out = got["n_in_mask"], got["n_out_mask"]
    mixed = (n_in * got["ssim_in_mask"] + n_out * got["ssim_out_mask"]) / (n_in + n_out)
    assert got["ssim_crop"] == pytest.approx(want, abs=1e-9)
    assert mixed == pytest.approx(want, abs=1e-9)


def test_ssim_split_locates_the_error():
    gt, roi, noise = _two_slabs()
    background = gt.copy()
    background[~roi] += noise[~roi]
    inside = gt.copy()
    inside[roi] += noise[roi]
    bg = ssim_mask_split(background, gt, roi)
    inn = ssim_mask_split(inside, gt, roi)
    assert bg["ssim_in_mask"] > bg["ssim_out_mask"]
    assert inn["ssim_in_mask"] < inn["ssim_out_mask"]


def test_ssim_split_rejects_other_layouts():
    gt, roi, _ = _two_slabs()
    with pytest.raises(ValueError, match="ssim_shape_mismatch"):
        ssim_mask_split(np.transpose(gt, (2, 3, 0, 1)), gt, roi)
    with pytest.raises(ValueError, match="ssim_shape_mismatch"):
        ssim_mask_split(gt, gt, np.ones((*roi.shape, 6), bool))


def test_ssimsplit_stage_flags_a_wrong_array(tmp_path, monkeypatch):
    gt, roi, noise = _two_slabs()
    arm = gt + noise
    ssim = ssim_mask_split(arm, gt, roi)["ssim_crop"]
    gt_full = np.concatenate([np.full((*roi.shape, 2), 0.8), gt], axis=-1)

    class Ref:
        gt_full01 = gt_full
        nb0 = 2
        roi_threshold = 0.02

    table_ids = list(
        dict.fromkeys(
            [base for _, _, base in BIAS_ARMS] + [key for key, *_ in DIMENSIONS]
        )
    )
    table_rows = [
        {
            "id": row_id,
            "psnr_roi": "26.0",
            "ssim_roi": str(ssim + (0.001 if row_id == "drcnet_rgs_k16_s010" else 0.0)),
            "fa_mae": "0.04",
        }
        for row_id in table_ids
    ]
    registry = {
        f"{base}_seed{seed}": {
            "image_metrics": {
                "variants": {"clip": {"roi": {"psnr": 26.0, "ssim": ssim}}}
            },
            "dti_metrics": {"fa_mae": 0.04},
        }
        for _, _, base in BIAS_ARMS
        for seed in REPLICATE_SEEDS
    }
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_inventory",
        lambda path: {"reference": {"roi_voxels": int(roi.sum())}},
    )
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_reference", lambda cfg, root: Ref()
    )
    monkeypatch.setattr(
        "paper_eval.tier0b_gates.load_audit_dwi01",
        lambda row_id, sigma, root, ref, ref_cfg: arm,
    )
    monkeypatch.setattr("paper_eval.tier0b_gates._table_rows", lambda root: table_rows)
    monkeypatch.setattr("paper_eval.tier0b_gates.load_registry", lambda path: registry)
    payload = build_ssimsplit(tmp_path, tmp_path)
    failed = [item for item in payload["checks"] if item["level"] == "FAIL"]
    assert [item["row"] for item in failed] == ["drcnet_rgs_k16_s010"]
    assert payload["counts"]["FAIL"] == 1
    assert payload["counts"]["PASS"] == 15
    checked = [item["row"] for item in payload["checks"]]
    assert len(checked) == len(set(checked))
    report = json.loads((tmp_path / "ssim_mask_split.json").read_text(encoding="utf-8"))
    assert len(report["runs"]) == 12
    assert [row["id"] for row in report["architectures"]] == [
        key for key, *_ in DIMENSIONS
    ]


MEASURED_SSIM_GAINS = {  # read-only run of 2026-12-31: crop, then in-mask
    ("DRCNet", 91021): (0.0038, 0.0080),
    ("DRCNet", 91031): (0.0051, 0.0095),
    ("DRCNet", 91041): (0.0018, 0.0030),
    ("Restormer", 91021): (0.0068, 0.0103),
    ("Restormer", 91031): (0.0021, 0.0100),
    ("Restormer", 91041): (0.0033, -0.0017),
}


def test_versioned_ssim_split():
    path = ROOT / "experiments" / "tier0b_results" / "ssim_mask_split.json"
    if not path.is_file():
        raise AssertionError("ssim_mask_split.json is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    table = {
        row["id"]: row
        for row in csv.DictReader(
            (ROOT / "experiments" / "tier0b_results" / "dbrain_v2_table.csv").open(
                encoding="utf-8"
            )
        )
    }
    registry = load_registry(
        ROOT / "experiments" / "tier0b_results" / "seed_registry.jsonl"
    )
    runs = report["runs"]
    assert len(runs) == 12
    assert report["roi_voxels"] == ROI_VOXELS
    keys = {(row["backbone"], row["sampling"], int(row["seed"])) for row in runs}
    assert keys == {
        (backbone, sampling, seed)
        for backbone, sampling, _ in BIAS_ARMS
        for seed in (NOISE_SEED, *REPLICATE_SEEDS)
    }
    by_key = {(row["backbone"], row["sampling"], int(row["seed"])): row for row in runs}
    crop_wins = mask_wins = 0
    lost = []
    for (backbone, seed), (crop, mask) in MEASURED_SSIM_GAINS.items():
        rgs = by_key[backbone, "rgs", seed]
        seq = by_key[backbone, "sequential", seed]
        for row in (rgs, seq):
            want = published_metrics(row["id"], table, registry)
            assert row["ssim_roi"] == pytest.approx(want["ssim_roi"], abs=1e-12)
        got_crop = rgs["ssim_roi"] - seq["ssim_roi"]
        got_mask = rgs["ssim_in_mask"] - seq["ssim_in_mask"]
        assert got_crop == pytest.approx(crop, abs=1e-4)
        assert got_mask == pytest.approx(mask, abs=1e-4)
        crop_wins += got_crop > 0
        mask_wins += got_mask > 0
        if got_mask <= 0:
            lost.append((backbone, seed))
    assert crop_wins == 6
    assert mask_wins == 5
    assert lost == [("Restormer", 91041)]


MEASURED_IN_MASK = {  # read-only run of 2026-12-31
    "drcnet_rgs_k16_s010": 0.9180,
    "plain_cnn_2d_k16": 0.8913,
    "res_cnn_2d_k16": 0.9092,
    "restormer_2d_k16": 0.9237,
    "restormer_rgs_k16_s010": 0.9239,
    "restormer3d_large_k16": 0.9287,
}


def test_versioned_architecture_split():
    path = ROOT / "experiments" / "tier0b_results" / "ssim_mask_split.json"
    if not path.is_file():
        raise AssertionError("ssim_mask_split.json is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    if "architectures" not in report:
        raise AssertionError("architectures is missing")
    table = {
        row["id"]: row
        for row in csv.DictReader(
            (ROOT / "experiments" / "tier0b_results" / "dbrain_v2_table.csv").open(
                encoding="utf-8"
            )
        )
    }
    rows = report["architectures"]
    assert [row["id"] for row in rows] == [key for key, *_ in DIMENSIONS]
    by_id = {row["id"]: row for row in rows}
    for row_id, want in MEASURED_IN_MASK.items():
        got = by_id[row_id]
        assert got["ssim_roi"] == pytest.approx(
            float(table[row_id]["ssim_roi"]), abs=1e-12
        )
        assert got["ssim_in_mask"] == pytest.approx(want, abs=1e-4)
    rest2d = by_id["restormer_2d_k16"]
    rest3d = by_id["restormer_rgs_k16_s010"]
    large = by_id["restormer3d_large_k16"]
    assert rest2d["ssim_roi"] > rest3d["ssim_roi"]
    assert rest2d["ssim_in_mask"] <= rest3d["ssim_in_mask"]
    assert large["ssim_in_mask"] == max(row["ssim_in_mask"] for row in rows)


@pytest.mark.skipif(
    __import__("os").environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1",
)
def test_noise_floor_is_rician():
    from scipy.special import ive

    from paper_eval.dbrain_image_rows import noisy_dwi01
    from utils.eval_protocol import compute_roi_mask

    path = ROOT / "experiments" / "tier0b_results" / "intensity_bias.json"
    nii = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
    if not path.is_file() or not nii.is_file():
        pytest.skip("bias report or real dbrain volume is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    inv = load_inventory(ROOT / "experiments" / "dbrain_dti_rows.yaml")
    ref = load_reference(inv["reference"], ROOT)
    gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
    roi = compute_roi_mask(gt01, ref.roi_threshold)
    clean = gt01[roi].astype(np.float64)
    sigma = float(report["sigma"])
    scaled = clean * clean / (2.0 * sigma * sigma)
    rice = (
        sigma
        * np.sqrt(np.pi / 2.0)
        * ((1.0 + scaled) * ive(0, scaled / 2.0) + scaled * ive(1, scaled / 2.0))
    )
    theoretical = float((rice - clean).mean())
    noisy = noisy_dwi01(
        ref,
        sigma,
        seed=NOISE_SEED,
        noise_type=str(inv["reference"].get("noise_type", "rician")),
    )
    measured = intensity_bias(noisy, gt01, roi)["bias"]
    assert abs(theoretical - report["noise_floor_bias"]) < 5e-4
    assert abs(measured - report["noise_floor_bias"]) < 5e-4


def test_cli_writes_json_and_exit_code(tmp_path):
    code = main(["--stage", "smoke", "--root", str(ROOT), "--out", str(tmp_path)])
    assert code == 1
    dest = tmp_path / "gates" / "smoke.json"
    assert dest.is_file()
    payload = json.loads(dest.read_text(encoding="utf-8"))
    assert payload["counts"]["FAIL"] >= 1


def test_no_duplicated_constants():
    tree = ast.parse(GATES.read_text(encoding="utf-8"))
    banned = {192, 91021}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in banned:
            raise AssertionError(f"literal {node.value} duplicated in tier0b_gates.py")


@pytest.mark.skipif(
    __import__("os").environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1",
)
def test_real_noisy_export_passes_array_check():
    nii = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
    export = ROOT / "tmp/paper_final_k16_dbrain_exports/arrays/noisy/denoised_noisy.npy"
    if not nii.is_file() or not export.is_file():
        pytest.skip("real dbrain volume or noisy export is missing")
    inv = load_inventory(ROOT / "experiments" / "dbrain_dti_rows.yaml")
    ref = load_reference(inv["reference"], ROOT)
    checks = check_array(export, ref, row="noisy_s010")
    assert not any(item.level == "FAIL" for item in checks)
