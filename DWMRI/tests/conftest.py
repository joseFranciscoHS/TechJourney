"""Shared synthetic D-Brain phantom for the Tier 0b metric tests."""

import nibabel as nib
import numpy as np
import pytest

from paper_eval.dbrain_dti_rows import load_reference

NB0, G, B = 6, 30, 2500.0
PROLATE = np.diag([1.6e-3, 0.4e-3, 0.4e-3])
SEED_A, SEED_B = 91021, 91022


def encode_bmatrix(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


@pytest.fixture
def synth(tmp_path):
    """6x6x7 FOV phantom (crop Z=6) with a 2x2x2 prolate tissue block, like D-Brain."""
    v = np.random.default_rng(91021).normal(size=(G, 3))
    g = v / np.linalg.norm(v, axis=1, keepdims=True)
    np.savetxt(
        tmp_path / "bm.txt",
        np.vstack([np.zeros((NB0, 6)), encode_bmatrix(np.full(G, B), g)]),
    )
    g_full = np.vstack([np.zeros((NB0, 3)), g])
    bvals = np.r_[np.zeros(NB0), np.full(G, B)]
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_full, PROLATE, g_full))
    vol = np.full((6, 6, 7, NB0 + G), 5.0)
    vol[2:4, 2:4, 2:4, :] = signal
    nib.save(
        nib.Nifti1Image(vol.astype(np.float32), np.eye(4)), str(tmp_path / "synth.nii")
    )
    ref_cfg = {
        "nii": "synth.nii",
        "bmatrix": "bm.txt",
        "bvalue": B,
        "crop": [6, 6, 6],
        "nb0": NB0,
        "n_dwi": G,
        "roi_threshold": 0.02,
        "roi_voxels": 8,
        "noise_type": "rician",
        "noise_seed": SEED_A,
        "noise_alt_seed": SEED_B,
        "noise_check_z": None,
    }
    return tmp_path, ref_cfg, load_reference(ref_cfg, tmp_path)
