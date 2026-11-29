"""Empirical noise-realization check for denoised D-Brain arrays (Tier 0b)."""

import os
from pathlib import Path

import numpy as np
import pytest

from paper_eval.noise_provenance import check_noise_realization
from utils.noise import add_noise

SEED_A, SEED_B = 91021, 91022
NB0, CROP = 2, (10, 10, 10)
ROOT = Path(__file__).resolve().parents[1]
ARRAYS = ROOT / "tmp" / "paper_final_k16_dbrain_exports" / "arrays"
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"


@pytest.fixture
def gt_fov01():
    # Full FOV is one slice taller than the crop, like D-Brain (Z=97 vs 96).
    return (
        np.random.default_rng(0).uniform(0.1, 0.9, (10, 10, 11, 14)).astype(np.float32)
    )


def _noisy(gt_fov01, seed, sigma=0.1):
    np.random.seed(seed)
    return add_noise(gt_fov01, sigma, noise_type="rician")


def _partial_denoise(gt_fov01, seed):
    noisy = _noisy(gt_fov01, seed)[: CROP[0], : CROP[1], : CROP[2], NB0:]
    gt = gt_fov01[: CROP[0], : CROP[1], : CROP[2], NB0:]
    extra = np.random.default_rng(1).normal(0.0, 0.05, gt.shape)
    return gt + 0.4 * (noisy - gt) + extra


def _check(arm, gt_fov01, expected, alt):
    return check_noise_realization(
        arm,
        gt_fov01,
        sigma=0.1,
        expected_seed=expected,
        alt_seed=alt,
        nb0=NB0,
        crop=CROP,
    )


def test_noise_check_identifies_generating_seed(gt_fov01):
    arm = _partial_denoise(gt_fov01, SEED_A)
    right = _check(arm, gt_fov01, SEED_A, SEED_B)
    wrong = _check(arm, gt_fov01, SEED_B, SEED_A)
    assert right["noise_realization_ok"] is True
    assert wrong["noise_realization_ok"] is False
    assert right["noise_corr_expected"] > 0.5
    assert abs(right["noise_corr_alt"]) < 0.05


def test_noise_check_restores_global_rng(gt_fov01):
    arm = _partial_denoise(gt_fov01, SEED_A)
    np.random.seed(123)
    before = np.random.get_state()
    _check(arm, gt_fov01, SEED_A, SEED_B)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_noise_check_rejects_wrong_crop(gt_fov01):
    arm = _partial_denoise(gt_fov01, SEED_A)[:, :, :-1]
    with pytest.raises(ValueError, match="shape_mismatch"):
        _check(arm, gt_fov01, SEED_A, SEED_B)


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to check the real D-Brain exports",
)
@pytest.mark.skipif(
    not (REAL_NII.exists() and (ARRAYS / "drcnet3d").exists()),
    reason="D-Brain data and exports are local only",
)
def test_real_hybrid_exports_used_seed_91022():
    import nibabel as nib

    from utils.data import apply_normalization, normalize_spatial_dimensions_with_params

    raw = np.asarray(nib.load(str(REAL_NII)).dataobj, dtype=np.float64)
    gt_fov01, params = normalize_spatial_dimensions_with_params(raw)
    del raw
    params = np.asarray(params, dtype=np.float64)

    def arm(name):
        vol = np.load(ARRAYS / name / f"denoised_{name}.npy")
        return apply_normalization(vol, params)[..., 6:]

    def check(name):
        return check_noise_realization(
            arm(name),
            gt_fov01,
            sigma=0.1,
            expected_seed=SEED_A,
            alt_seed=SEED_B,
            nb0=6,
            crop=(128, 128, 96),
            z_range=(40, 56),
        )

    assert check("noisy")["noise_realization_ok"] is True
    drc = check("drcnet3d")
    assert drc["noise_realization_ok"] is False
    assert drc["noise_corr_alt"] > drc["noise_corr_expected"] + 0.05
