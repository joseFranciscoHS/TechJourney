"""Tests for rewriting exported D-Brain bvecs sidecars."""

import numpy as np
import pytest

from paper_eval.rewrite_dbrain_bvecs import rewrite_arm_bvecs
from utils.data import DBrainDataLoader


def _unit_dirs(n, seed=7):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _encode(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


def _reference(tmp_path):
    g = _unit_dirs(8)
    bmat = np.vstack([np.zeros((2, 6)), _encode(np.full(8, 2500.0), g)])
    path = tmp_path / "bmatrix.txt"
    np.savetxt(path, bmat)
    gtab = DBrainDataLoader(
        nii_path="__unused__", bvecs_path=str(path), bvalue=2500
    ).load_gradient_table()
    return np.asarray(gtab.bvals), np.asarray(gtab.bvecs)


def test_rewrite_backs_up_and_replaces(tmp_path):
    bvals, bvecs = _reference(tmp_path)
    arm = tmp_path / "drcnet3d"
    arm.mkdir()
    np.savetxt(arm / "bvals", bvals[None, :], fmt="%g")
    corrupt = np.zeros_like(bvecs)
    np.savetxt(arm / "bvecs", corrupt.T, fmt="%.6f")
    assert rewrite_arm_bvecs(arm, bvals, bvecs)
    assert (arm / "bvecs.corrupt_bmatrix_cols345").exists()
    written = np.loadtxt(arm / "bvecs").T
    np.testing.assert_allclose(written, bvecs, atol=1e-6)
    # A second pass must not overwrite the backup of the corrupt file.
    assert rewrite_arm_bvecs(arm, bvals, bvecs)
    backed = np.loadtxt(arm / "bvecs.corrupt_bmatrix_cols345").T
    np.testing.assert_allclose(backed, corrupt, atol=1e-6)


def test_rewrite_rejects_mismatched_bvals(tmp_path):
    bvals, bvecs = _reference(tmp_path)
    arm = tmp_path / "mppca"
    arm.mkdir()
    bad = bvals.copy()
    bad[2] = 1000.0
    np.savetxt(arm / "bvals", bad[None, :], fmt="%g")
    np.savetxt(arm / "bvecs", bvecs.T, fmt="%.6f")
    with pytest.raises(ValueError, match="bvals do not match"):
        rewrite_arm_bvecs(arm, bvals, bvecs)


def test_rewrite_skips_missing_bvecs(tmp_path):
    bvals, bvecs = _reference(tmp_path)
    arm = tmp_path / "empty"
    arm.mkdir()
    assert rewrite_arm_bvecs(arm, bvals, bvecs) is False
