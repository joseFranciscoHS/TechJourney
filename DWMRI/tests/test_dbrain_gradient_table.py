"""Regression tests for D-Brain ExploreDTI b-matrix decoding (Evaluation 2, critical finding 1)."""

from pathlib import Path

import dipy.reconst.dti as dti
import numpy as np
import pytest
from dipy.core.gradients import gradient_table

from paper_eval.dti_metrics import compute_dti_errors
from utils.data import DBrainDataLoader
from utils.gradients import decode_explore_dti_bmatrix, direction_design_condition

REAL_BMATRIX = (
    Path(__file__).resolve().parents[1]
    / "dbrain"
    / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"
)
PROLATE = np.diag([1.6e-3, 0.4e-3, 0.4e-3])  # FA = 0.70711, MD = 8e-4 mm^2/s


def _unit_dirs(n, seed=91021):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _encode(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


def _with_b0(g, b=2500.0, n_b0=6):
    return np.vstack([np.zeros((n_b0, 6)), _encode(np.full(len(g), b), g)])


def _angle_deg(u, v):
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(u * v, axis=1)), 0.0, 1.0)))


def _legacy_decode(m):
    """Pre-fix behaviour (columns 3-5 normalized); kept only to pin the regression."""
    v = np.asarray(m, dtype=np.float64)[:, 3:6].copy()
    n = np.linalg.norm(v, axis=1)
    v[n > 1e-8] /= n[n > 1e-8, None]
    return v


def test_round_trip_recovers_directions_and_bvalues():
    g = _unit_dirs(60)
    bvals, bvecs = decode_explore_dti_bmatrix(_encode(np.full(60, 2500.0), g))
    np.testing.assert_allclose(bvals, 2500.0, rtol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(bvecs, axis=1), 1.0, atol=1e-12)
    assert _angle_deg(bvecs, g).max() < 1e-4


def test_b0_rows_decode_to_zero():
    bvals, bvecs = decode_explore_dti_bmatrix(_with_b0(_unit_dirs(3)))
    assert np.all(bvals[:6] == 0.0) and np.all(bvecs[:6] == 0.0)
    assert np.all(bvals[6:] > 0.0)


def test_axis_and_yz_plane_directions():
    s = 1.0 / np.sqrt(2.0)
    g = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, s, -s], [s, 0, s]], dtype=np.float64
    )
    _, bvecs = decode_explore_dti_bmatrix(_encode(np.full(len(g), 1000.0), g))
    assert _angle_deg(bvecs, g).max() < 1e-4


def test_sign_is_canonical_and_deterministic():
    g = _unit_dirs(20)
    _, a = decode_explore_dti_bmatrix(_encode(np.full(20, 2500.0), g))
    _, b = decode_explore_dti_bmatrix(_encode(np.full(20, 2500.0), -g))
    np.testing.assert_allclose(a, b, atol=1e-12)
    idx = np.argmax(np.abs(a), axis=1)
    assert np.all(a[np.arange(len(a)), idx] > 0.0)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda m: m * np.array([1, 0.5, 0.5, 1, 0.5, 1]),  # off-diagonals not doubled
        lambda m: m[:, [0, 3, 5, 1, 2, 4]],  # FSL-like [xx, yy, zz, xy, xz, yz]
    ],
)
def test_wrong_convention_is_rejected(corrupt):
    m = _encode(np.full(10, 2500.0), _unit_dirs(10))
    with pytest.raises(ValueError, match="rank-1"):
        decode_explore_dti_bmatrix(corrupt(m))


def test_rejects_bad_shape():
    with pytest.raises(ValueError, match=r"\(N, 6\)"):
        decode_explore_dti_bmatrix(np.zeros((5, 3)))


def test_design_is_well_conditioned_and_legacy_is_not():
    m = _encode(np.full(60, 2500.0), _unit_dirs(60))
    _, bvecs = decode_explore_dti_bmatrix(m)
    assert direction_design_condition(bvecs) < 10.0  # measured 2.08
    assert direction_design_condition(_legacy_decode(m)) > 1e6  # measured 1.6e16


def test_tensor_fit_recovers_known_fa_md_and_legacy_does_not():
    g = _unit_dirs(60)
    m = _with_b0(g)
    bvals, bvecs = decode_explore_dti_bmatrix(m)
    g_true = np.vstack(
        [np.zeros((6, 3)), g]
    )  # simulate with TRUE directions (not decoded)
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_true, PROLATE, g_true))
    voxel = signal[None, None, None, :]
    fit = dti.TensorModel(gradient_table(bvals, bvecs=bvecs)).fit(voxel)
    assert abs(float(fit.fa.squeeze()) - 0.70711) < 1e-4
    assert abs(float(fit.md.squeeze()) - 8e-4) < 1e-8
    legacy = dti.TensorModel(gradient_table(bvals, bvecs=_legacy_decode(m))).fit(voxel)
    assert abs(float(legacy.fa.squeeze()) - 0.70711) > 0.1  # measured FA 0.52


def test_loader_decodes_and_keeps_nominal_bvalue(tmp_path):
    g = _unit_dirs(60)
    path = tmp_path / "bmatrix.txt"
    np.savetxt(path, _with_b0(g))
    gtab = DBrainDataLoader(
        nii_path="__unused__", bvecs_path=str(path), bvalue=2500
    ).load_gradient_table()
    assert int(gtab.b0s_mask.sum()) == 6
    np.testing.assert_allclose(gtab.bvals[6:], 2500.0)
    assert _angle_deg(np.asarray(gtab.bvecs)[6:], g).max() < 1e-4


def test_loader_rejects_bvalue_mismatch(tmp_path):
    path = tmp_path / "bmatrix.txt"
    np.savetxt(path, _with_b0(_unit_dirs(10)))
    loader = DBrainDataLoader(nii_path="__unused__", bvecs_path=str(path), bvalue=1000)
    with pytest.raises(ValueError, match="does not match"):
        loader.load_gradient_table()


def _phantom(bvals, g_true, shape=(4, 4, 4)):
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_true, PROLATE, g_true))
    vol = np.zeros(shape + (len(bvals),))
    vol[1:3, 1:3, 1:3, :] = signal  # tissue block, background stays 0
    return vol


def test_dti_gate_passes_with_physical_units():
    g = _unit_dirs(60)
    bvals, bvecs = decode_explore_dti_bmatrix(_with_b0(g))
    gt = _phantom(bvals, np.vstack([np.zeros((6, 3)), g]))
    out = compute_dti_errors(gt, gt, bvals, bvecs)
    assert 1e-4 <= out["dti_gt_tissue_md_median"] <= 5e-3
    assert out["fa_mae"] == pytest.approx(0.0, abs=1e-6)


def test_dti_gate_rejects_wrong_bvalue_units():
    g = _unit_dirs(60)
    bvals, bvecs = decode_explore_dti_bmatrix(_with_b0(g))
    gt = _phantom(bvals, np.vstack([np.zeros((6, 3)), g]))
    wrong_units = np.where(
        bvals > 0, bvals * 1e-3, 0.0
    )  # e.g. ms/um^2 vs s/mm^2 -> MD x1e3
    with pytest.raises(ValueError, match="dti_gt_sanity_failed"):
        compute_dti_errors(gt, gt, wrong_units, bvecs)


@pytest.mark.skipif(
    not REAL_BMATRIX.exists(), reason="D-Brain data is gitignored; local only"
)
def test_real_dbrain_bmatrix_decodes_cleanly():
    bvals, bvecs = decode_explore_dti_bmatrix(np.loadtxt(REAL_BMATRIX))
    assert int(np.sum(bvals == 0)) == 6
    np.testing.assert_allclose(bvals[bvals > 0], 2500.0, atol=1e-2)
    assert direction_design_condition(bvecs[bvals > 0]) < 10.0  # measured 1.58
