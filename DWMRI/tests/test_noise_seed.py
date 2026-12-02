"""D-Brain noise can be pinned independently of the training seed."""

import os
from pathlib import Path

import numpy as np
import pytest
from munch import munchify

from utils.data import DBrainDataLoader
from utils.repro_seed import resolve_noise_seed, set_seed

ROOT = Path(__file__).resolve().parents[1]
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
REAL_BVECS = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"


def test_loader_noise_seed_matches_legacy_global_stream(synth):
    tmp, _, _ = synth
    kw = dict(
        nii_path=str(tmp / "synth.nii"),
        bvecs_path=str(tmp / "bm.txt"),
        bvalue=2500,
        noise_sigma=0.1,
    )
    set_seed(91021)
    legacy = DBrainDataLoader(**kw).load_data()[1]
    set_seed(5)
    pinned = DBrainDataLoader(**kw, noise_seed=91021).load_data()[1]
    assert np.array_equal(legacy, pinned)


def test_loader_other_noise_seed_differs(synth):
    tmp, _, _ = synth
    kw = dict(
        nii_path=str(tmp / "synth.nii"),
        bvecs_path=str(tmp / "bm.txt"),
        bvalue=2500,
        noise_sigma=0.1,
    )
    first = DBrainDataLoader(**kw, noise_seed=1).load_data()[1]
    second = DBrainDataLoader(**kw, noise_seed=2).load_data()[1]
    assert not np.array_equal(first, second)


def test_resolve_noise_seed_defaults_to_train_seed():
    settings = munchify({"train": {"seed": 91021}, "data": {"noise_seed": None}})
    assert resolve_noise_seed(settings) == 91021
    settings.data.noise_seed = 3
    assert resolve_noise_seed(settings) == 3


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to compare the real D-Brain noise draw",
)
def test_real_dbrain_noise_seed_bit_identical():
    if not REAL_NII.is_file() or not REAL_BVECS.is_file():
        pytest.skip("real D-Brain phantom is not in dbrain/")
    kw = dict(
        nii_path=str(REAL_NII),
        bvecs_path=str(REAL_BVECS),
        bvalue=2500,
        noise_sigma=0.1,
    )
    set_seed(91021)
    legacy = DBrainDataLoader(**kw).load_data()[1]
    set_seed(5)
    pinned = DBrainDataLoader(**kw, noise_seed=91021).load_data()[1]
    assert np.array_equal(legacy, pinned)
