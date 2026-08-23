"""Tests for Stanford ROI DWI comparison figures."""

from pathlib import Path

import numpy as np
import pytest

from paper_eval.plot_fixels import (
    TRIPLANAR_PLANES,
    load_rois,
    plane_roi,
    roi_slice,
    roi_to_cube,
)
from paper_eval.plot_stanford_roi_dwi import dwi_figure_filename, pick_dwi_index


def _stanford_bvals() -> np.ndarray:
    path = (
        Path(__file__).resolve().parents[1]
        / "tmp"
        / "paper_final_k16_stanford_fixels"
        / "arrays"
        / "noisy"
        / "bvals"
    )
    return np.loadtxt(path).ravel()


def test_pick_dwi_index_mid_skips_b0s_on_real_bvals():
    bvals = _stanford_bvals()
    assert int(np.sum(bvals < 50)) == 10
    idx = pick_dwi_index(bvals)
    assert idx == 85
    assert float(bvals[idx]) > 100.0


def test_pick_dwi_index_rejects_b0_accepts_volume_20():
    bvals = _stanford_bvals()
    with pytest.raises(ValueError, match="b0"):
        pick_dwi_index(bvals, 9)
    assert pick_dwi_index(bvals, 20) == 20
    assert float(bvals[20]) > 100.0


def test_pick_dwi_index_out_of_range():
    bvals = np.array([0.0, 2000.0, 2000.0])
    with pytest.raises(ValueError, match="out of range"):
        pick_dwi_index(bvals, 3)


def test_dwi_figure_filename_does_not_collide_with_fixels():
    fname = dwi_figure_filename("callosal_crossing")
    assert fname == "stanford_dwi_callosal_crossing.png"
    assert fname != "stanford_fixels_callosal_crossing.png"
    assert fname != "stanford_fixels_callosal_crossing_unmasked.png"


def test_dwi_zoom_faces_are_10x10():
    vol = np.zeros((80, 106, 76), dtype=np.float32)
    yaml_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "paper_eval"
        / "stanford_fixel_rois.yaml"
    )
    for roi in load_rois(str(yaml_path)):
        cube = roi_to_cube(roi, vol.shape)
        for axis, _name in TRIPLANAR_PLANES:
            sl = roi_slice(vol, plane_roi(cube, axis))
            assert sl.shape == (10, 10)
