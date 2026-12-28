"""CPU image rows: noisy input, MP-PCA and Patch2Self under image protocol v2."""

import csv
import math
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from paper_eval.dbrain_image_rows import (
    OUTPUT_FIELDS,
    build_image_rows,
    load_arm_dwi01,
    load_image_inventory,
    noise_gap_ok,
    noisy_dwi01,
    validate_image_inventory,
    write_outputs,
)
from paper_eval.dti_metrics import evaluate_dti_canonical
from utils.eval_protocol import evaluate_image_canonical
from utils.noise import add_noise

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "experiments" / "dbrain_image_rows.yaml"
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
SEED_A = 91021


def _close(got, expected):
    if isinstance(got, float) and isinstance(expected, float):
        if math.isnan(got) and math.isnan(expected):
            return True
    return got == pytest.approx(expected, abs=1e-9)


def _image_of(dwi01, ref):
    return evaluate_image_canonical(
        dwi01,
        ref.gt_full01[..., ref.nb0 :],
        roi_threshold=ref.roi_threshold,
        n_volumes=dwi01.shape[-1],
    )


def test_noisy_row_matches_runner_draw_and_restores_rng(synth):
    _root, ref_cfg, ref = synth
    np.random.seed(7)
    state = np.random.get_state()
    got = noisy_dwi01(ref, 0.1, seed=SEED_A, noise_type=ref_cfg["noise_type"])
    restored = np.random.random(5)
    np.random.set_state(state)
    np.testing.assert_array_equal(restored, np.random.random(5))

    np.random.seed(SEED_A)
    expected = add_noise(ref.gt_fov01, 0.1, noise_type=ref_cfg["noise_type"])
    tx, ty, tz = ref.crop
    cropped = np.ascontiguousarray(
        expected[:tx, :ty, :tz, ref.nb0 : ref.gt_full01.shape[-1]], dtype=np.float32
    )
    np.testing.assert_array_equal(got, cropped)


def test_rows_match_direct_canonical(synth):
    root, ref_cfg, ref = synth
    tx, ty, tz = ref.crop
    np.random.seed(SEED_A)
    noisy = add_noise(ref.gt_fov01, 0.1, noise_type="rician")
    dwi = np.ascontiguousarray(noisy[:tx, :ty, :tz, ref.nb0 :], dtype=np.float32)
    np.save(root / "arm.npy", dwi)
    nib.save(
        nib.Nifti1Image(np.asarray(noisy, dtype=np.float32), np.eye(4)),
        str(root / "full.nii.gz"),
    )
    rows = [
        {
            "id": "noisy",
            "label": "Noisy",
            "sigma": 0.1,
            "source": {"kind": "noisy_input"},
        },
        {
            "id": "npy",
            "label": "NPY",
            "sigma": 0.1,
            "source": {"kind": "dwi01_npy", "path": "arm.npy"},
        },
        {
            "id": "nii",
            "label": "NIfTI",
            "sigma": 0.1,
            "source": {"kind": "nifti_fov01", "path": "full.nii.gz"},
        },
    ]
    inv = {"reference_inventory": "experiments/dbrain_dti_rows.yaml", "rows": rows}
    scored = {
        row["id"]: row for row in build_image_rows(inv, root, ref=ref, ref_cfg=ref_cfg)
    }

    direct_arm = _image_of(dwi, ref)
    for row_id in ("npy", "nii"):
        for key in ("psnr", "ssim", "mse"):
            assert _close(
                scored[row_id][f"clip_{key}"],
                direct_arm["variants"]["clip"]["full"][key],
            )
            assert _close(
                scored[row_id][f"clip_{key}_roi"],
                direct_arm["variants"]["clip"]["roi"][key],
            )
            assert _close(
                scored[row_id][f"rescale_{key}"],
                direct_arm["variants"]["rescale_per_volume"]["full"][key],
            )
        assert scored[row_id]["fa_mae"] is None

    drawn = noisy_dwi01(ref, 0.1, seed=SEED_A, noise_type="rician")
    direct_noisy = _image_of(drawn, ref)
    dti = evaluate_dti_canonical(
        drawn,
        ref.gt_full01,
        ref.norm_params,
        ref.bvals,
        ref.bvecs,
        nb0=ref.nb0,
        roi_threshold=ref.roi_threshold,
    )
    assert _close(
        scored["noisy"]["clip_psnr"], direct_noisy["variants"]["clip"]["full"]["psnr"]
    )
    assert scored["noisy"]["fa_mae"] == pytest.approx(dti["fa_mae"], abs=1e-6)
    assert scored["noisy"]["md_mae_mm2_s"] == pytest.approx(dti["md_mae"], rel=1e-5)
    assert scored["noisy"]["dti_protocol_version"] == 2
    assert load_arm_dwi01(rows[2], ref, root).shape == dwi.shape


def test_array_row_rejects_physical_scale(synth):
    root, ref_cfg, ref = synth
    shape = ref.gt_full01[..., ref.nb0 :].shape
    np.save(root / "phys.npy", np.full(shape, 100.0, dtype=np.float32))
    row = {
        "id": "phys",
        "label": "Physical",
        "sigma": 0.1,
        "source": {"kind": "dwi01_npy", "path": "phys.npy"},
    }
    inv = {"reference_inventory": "x", "rows": [row]}
    with pytest.raises(ValueError, match="image_row_not_normalized"):
        build_image_rows(inv, root, ref=ref, ref_cfg=ref_cfg)


def test_noise_gate_keeps_sign_and_drops_the_margin():
    # Patch2Self's measured gap is about 0.001 and still the paper seed.
    assert noise_gap_ok({"noise_corr_expected": 0.1124, "noise_corr_alt": 0.1110})
    # A wrong-seed export (DRCNet on seed 91022) prefers the alternate seed.
    assert not noise_gap_ok({"noise_corr_expected": 0.13, "noise_corr_alt": 0.25})


def test_array_row_rejects_other_noise_realization(synth):
    root, ref_cfg, ref = synth
    tx, ty, tz = ref.crop
    np.random.seed(91022)
    noisy = add_noise(ref.gt_fov01, 0.1, noise_type="rician")
    dwi = np.ascontiguousarray(noisy[:tx, :ty, :tz, ref.nb0 :], dtype=np.float32)
    np.save(root / "alt.npy", dwi)
    row = {
        "id": "alt",
        "label": "Alt seed",
        "sigma": 0.1,
        "source": {"kind": "dwi01_npy", "path": "alt.npy"},
    }
    inv = {"reference_inventory": "x", "rows": [row]}
    with pytest.raises(ValueError, match="noise_realization_mismatch"):
        build_image_rows(inv, root, ref=ref, ref_cfg=ref_cfg)


def test_inventory_rejects_unknown_kind_and_bad_sigma():
    real = load_image_inventory(INVENTORY)
    assert len(real["rows"]) == 12
    assert real["reference_inventory"].endswith("dbrain_dti_rows.yaml")
    base = {
        "reference_inventory": "experiments/dbrain_dti_rows.yaml",
        "rows": [
            {
                "id": "x",
                "label": "X",
                "sigma": 0.1,
                "source": {"kind": "bogus"},
            }
        ],
    }
    with pytest.raises(ValueError, match="bogus"):
        validate_image_inventory(base)
    base["rows"][0]["source"] = {"kind": "noisy_input"}
    base["rows"][0]["sigma"] = 0.3
    with pytest.raises(ValueError, match="sigma"):
        validate_image_inventory(base)


def test_write_outputs_has_both_variant_columns(synth, tmp_path):
    root, ref_cfg, ref = synth
    inv = {
        "reference_inventory": "experiments/dbrain_dti_rows.yaml",
        "rows": [
            {
                "id": "noisy",
                "label": "Noisy",
                "sigma": 0.1,
                "source": {"kind": "noisy_input"},
            }
        ],
    }
    rows = build_image_rows(inv, root, ref=ref, ref_cfg=ref_cfg)
    paths = write_outputs(rows, tmp_path)
    with open(paths["csv"], newline="", encoding="utf-8") as fh:
        written = list(csv.DictReader(fh))
    assert list(written[0]) == list(OUTPUT_FIELDS)
    assert "clip_psnr" in written[0] and "rescale_psnr_roi" in written[0]
    assert float(written[0]["clip_psnr"]) == pytest.approx(rows[0]["clip_psnr"])
    assert written[0]["primary_postprocess"] == "clip"


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to score the real D-Brain noisy input",
)
@pytest.mark.skipif(
    not REAL_NII.exists(), reason="D-Brain data is gitignored; local only"
)
def test_real_noisy_row_sigma010_reproduces_review():
    inv = load_image_inventory(INVENTORY)
    row = build_image_rows(inv, ROOT, row_ids=["noisy_s010"])[0]
    assert row["roi_voxels"] == 506_452
    assert row["rescale_psnr"] == pytest.approx(17.83, abs=0.01)
    assert row["rescale_ssim"] == pytest.approx(0.3125, abs=1e-3)
    assert row["rescale_psnr_roi"] == pytest.approx(20.01, abs=0.01)
    assert abs(row["clip_psnr"] - row["rescale_psnr"]) <= 0.005
    assert row["fa_mae"] == pytest.approx(0.0464, abs=5e-4)
