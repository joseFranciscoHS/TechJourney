"""Canonical D-Brain DTI protocol: one stack, ROI = Omega_ROI^eval (Tier 0b)."""

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest

from paper_eval.baselines.mppca_run import run_mppca
from paper_eval.dti_metrics import (
    assemble_canonical_dti_stack,
    evaluate_dti_canonical,
    roi_mask_from_gt_threshold,
    save_dti_metrics,
)
from utils.data import (
    apply_normalization,
    invert_normalization,
    normalize_spatial_dimensions_with_params,
)
from utils.eval_protocol import compute_roi_mask
from utils.gradients import decode_explore_dti_bmatrix
from utils.repro_seed import set_seed

NB0, G, B = 6, 30, 2500.0
PROLATE = np.diag([1.6e-3, 0.4e-3, 0.4e-3])  # FA 0.70711, MD 8e-4 mm^2/s
ISO = np.eye(3) * 8e-4  # FA 0, same MD
BACKGROUND = 5.0  # physical > 0.02, so a physical-GT ROI covers the whole FOV
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
REAL_BM = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"
NATIVE_ARG = {
    "drcnet_hybrid_rgs/run.py": "reconstructed_dwis_native",
    "restormer_hybrid_rgs/run.py": "reconstructed_dwis_native",
    "drcnet_hybrid_rgs/run2d_hybrid.py": "recon_xyzv_native",
    "restormer_hybrid_rgs/run2d_hybrid.py": "recon_xyzv_native",
    "p2s/run.py": "den_dwi_native",
    "mds2s/run.py": "recon_native_xyzv",
    "paper_eval/baselines/mppca_run.py": "denoised_native",
}


def _unit_dirs(n, seed=91021):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    v[0] = np.array([1.0, 0.0, 0.0])  # guarantees a DWI whose native values exceed 1
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _encode(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


def _with_b0(g, b=B, n_b0=NB0):
    return np.vstack([np.zeros((n_b0, 6)), _encode(np.full(len(g), b), g)])


def _phantom(tensor, bvals, g_full, shape=(6, 6, 6)):
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_full, tensor, g_full))
    vol = np.full(shape + (len(bvals),), BACKGROUND)
    vol[2:4, 2:4, 2:4, :] = signal  # 2x2x2 tissue; background stays BACKGROUND
    return vol


def _calls(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and name in (getattr(node.func, "id", None), getattr(node.func, "attr", None))
    ]


@pytest.fixture
def case():
    g = _unit_dirs(G)
    bvals, bvecs = decode_explore_dti_bmatrix(_with_b0(g))
    g_full = np.vstack([np.zeros((NB0, 3)), g])
    gt_phys = _phantom(PROLATE, bvals, g_full)
    gt01, params = normalize_spatial_dimensions_with_params(gt_phys)
    params = np.asarray(params, dtype=np.float64)
    iso_phys = _phantom(ISO, bvals, g_full)
    iso01 = apply_normalization(iso_phys[..., NB0:], params[NB0:])
    return {
        "g": g,
        "bvals": bvals,
        "bvecs": bvecs,
        "gt01": gt01,
        "gt_phys": gt_phys,
        "params": params,
        "iso01": iso01,
    }


def _evaluate(case, dwi, **overrides):
    kwargs = dict(
        dwi_native_01=dwi,
        gt_full_01=case["gt01"],
        norm_params=case["params"],
        bvals=case["bvals"],
        bvecs=case["bvecs"],
        nb0=NB0,
    )
    kwargs.update(overrides)
    return evaluate_dti_canonical(**kwargs)


def test_perfect_reconstruction_has_zero_error(case):
    out = _evaluate(case, case["gt01"][..., NB0:])
    assert out["fa_mae"] == pytest.approx(0.0, abs=1e-9)
    assert out["md_mae"] == pytest.approx(0.0, abs=1e-12)
    assert out["dti_protocol_version"] == 2


def test_roi_is_omega_roi_eval_not_physical_gt(case):
    out = _evaluate(case, case["gt01"][..., NB0:])
    paper_roi = compute_roi_mask(case["gt01"][..., NB0:], 0.02)
    assert out["dti_roi_voxels"] == int(paper_roi.sum()) == 8
    assert out["dti_roi"] == "omega_roi_eval"
    # Legacy threshold on the physical GT covers the whole FOV (background is 5.0).
    assert roi_mask_from_gt_threshold(case["gt_phys"], 0.02).all()


def test_known_tensor_error_is_not_diluted_by_background(case):
    out = _evaluate(case, case["iso01"])
    assert out["fa_mae"] == pytest.approx(0.70711, abs=2e-3)
    assert out["md_mae"] == pytest.approx(0.0, abs=1e-6)


def test_native_values_above_one_are_not_clipped(case):
    assert case["iso01"].max() > 1.0
    den_phys, _ = assemble_canonical_dti_stack(
        case["iso01"], case["gt01"], case["params"], nb0=NB0
    )
    expected = invert_normalization(
        case["iso01"].astype(np.float64), case["params"][NB0:]
    )
    np.testing.assert_allclose(den_phys[..., NB0:], expected, rtol=1e-5, atol=1e-5)


def test_b0s_always_come_from_clean_gt(case):
    den_phys, gt_phys = assemble_canonical_dti_stack(
        case["iso01"], case["gt01"], case["params"], nb0=NB0
    )
    np.testing.assert_array_equal(den_phys[..., :NB0], gt_phys[..., :NB0])


def test_rejects_dwi_only_gradient_window(case):
    with pytest.raises(ValueError, match="gradient_window"):
        _evaluate(case, case["gt01"][..., NB0:], bvals=case["bvals"][NB0:])


def test_rejects_dwi_only_norm_params(case):
    with pytest.raises(ValueError, match="window_too_short"):
        _evaluate(case, case["gt01"][..., NB0:], norm_params=case["params"][NB0:])


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"norm_params": None}, "norm_params"),
        ({"roi_threshold": None}, "roi_threshold"),
    ],
)
def test_requires_norm_params_and_roi_threshold(case, override, match):
    with pytest.raises(ValueError, match=match):
        _evaluate(case, case["gt01"][..., NB0:], **override)


def test_skipped_metrics_carry_null_protocol_version(tmp_path):
    save_dti_metrics({"fa_mae": None}, str(tmp_path))
    payload = json.loads((tmp_path / "dti_metrics.json").read_text(encoding="utf-8"))
    assert "dti_protocol_version" in payload
    assert payload["dti_protocol_version"] is None


def _write_bmatrix(tmp_path, g):
    path = tmp_path / "bmatrix.txt"
    np.savetxt(path, _with_b0(g))
    return str(path)


def test_mppca_run_uses_canonical_stack(case, tmp_path):
    rng = np.random.default_rng(0)
    noisy = case["gt01"][..., NB0:] + rng.normal(0.0, 0.02, size=case["iso01"].shape)
    out_dir = tmp_path / "out"
    run_mppca(
        noisy.astype(np.float32),
        case["gt01"][..., NB0:].astype(np.float32),
        str(out_dir),
        patch_radius=2,
        bvecs_path=_write_bmatrix(tmp_path, case["g"]),
        bvalue=B,
        norm_params=case["params"],
        gt_full_xyzv=case["gt01"],
    )
    payload = json.loads((out_dir / "dti_metrics.json").read_text(encoding="utf-8"))
    assert payload["dti_protocol_version"] == 2
    assert payload["dti_roi_voxels"] == 8
    assert (out_dir / "denoised_native.npy").is_file()


def test_mppca_run_without_gt_full_skips_dti_instead_of_shifting(case, tmp_path):
    out_dir = tmp_path / "out"
    run_mppca(
        case["gt01"][..., NB0:].astype(np.float32),
        case["gt01"][..., NB0:].astype(np.float32),
        str(out_dir),
        patch_radius=2,
        bvecs_path=_write_bmatrix(tmp_path, case["g"]),
        bvalue=B,
        norm_params=case["params"],
    )
    payload = json.loads((out_dir / "dti_metrics.json").read_text(encoding="utf-8"))
    assert payload["fa_mae"] is None
    assert "gt_full" in payload["dti_skipped_reason"]


def test_mppca_run_rejects_misaligned_gt_full(case, tmp_path, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("mppca ran before gt_full validation")

    monkeypatch.setattr("paper_eval.baselines.mppca_run.mppca", _boom)
    with pytest.raises(ValueError, match="gt_full"):
        run_mppca(
            case["gt01"][..., NB0:].astype(np.float32),
            case["gt01"][..., NB0:].astype(np.float32),
            str(tmp_path / "out"),
            patch_radius=2,
            bvecs_path=_write_bmatrix(tmp_path, case["g"]),
            bvalue=B,
            norm_params=case["params"],
            gt_full_xyzv=case["gt01"][..., 1:],
        )


@pytest.mark.parametrize(("rel", "native"), list(NATIVE_ARG.items()))
def test_paper_arm_uses_canonical_dti_on_native_output(rel, native):
    path = SRC / rel
    assert not _calls(path, "try_compute_dti_errors")
    assert not _calls(path, "compute_dti_errors")
    calls = _calls(path, "evaluate_dti_canonical")
    assert calls, f"{rel} must call evaluate_dti_canonical"
    for call in calls:
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == native


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to fit the real D-Brain phantom",
)
@pytest.mark.skipif(
    not REAL_NII.exists(), reason="D-Brain data is gitignored; local only"
)
def test_real_dbrain_noisy_input_matches_evaluation2_reference():
    set_seed(91021)  # same order as the runners: seed, then load_data
    from utils.data import DBrainDataLoader

    loader = DBrainDataLoader(
        nii_path=str(REAL_NII),
        bvecs_path=str(REAL_BM),
        bvalue=2500,
        noise_sigma=0.1,
        noise_type="rician",
        n_coils=1,
    )
    gt, noisy = loader.load_data()
    gtab = loader.load_gradient_table()
    out = evaluate_dti_canonical(
        noisy[:128, :128, :96, 6:66],
        gt[:128, :128, :96, :66],
        loader.norm_params_,
        gtab.bvals,
        gtab.bvecs,
        nb0=6,
    )
    assert out["dti_roi_voxels"] == 506_452
    assert out["fa_mae"] == pytest.approx(0.0464, abs=5e-4)
    assert out["md_mae"] == pytest.approx(5.94e-5, rel=0.02)
