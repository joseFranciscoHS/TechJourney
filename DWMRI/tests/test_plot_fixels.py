"""Tests for Stanford fixel ROI slicing and locator rectangle coordinates."""

from pathlib import Path

import numpy as np
import pytest

from paper_eval.plot_fixels import (
    TRIPLANAR_PLANES,
    _centered_window,
    apply_wm_to_panel,
    full_slice,
    load_rois,
    locator_rectangle_xywh,
    plane_roi,
    roi_slice,
    roi_to_cube,
)
from paper_eval.scout_fixel_rois import score_cube


def test_roi_slice_10x10_preserves_trailing_dims():
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(80, 106, 76, 3, 3)).astype(np.float32)
    roi = {
        "name": "callosal_crossing",
        "axis": 2,
        "index": 39,
        "bbox": [[36, 46], [48, 58]],
    }
    cropped = roi_slice(vol, roi)
    assert cropped.shape == (10, 10, 3, 3)
    np.testing.assert_array_equal(cropped, vol[36:46, 48:58, 39])


def test_full_slice_bbox_matches_roi_slice():
    rng = np.random.default_rng(0)
    vol = rng.random((80, 106, 76))
    roi = {"axis": 2, "index": 40, "bbox": [[12, 22], [33, 43]]}
    cropped = roi_slice(vol, roi)
    full = full_slice(vol, roi)
    (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
    np.testing.assert_array_equal(full[b0lo:b0hi, b1lo:b1hi], cropped)
    assert full.shape == (80, 106)


def test_locator_rectangle_matches_imshow_transpose_origin_lower():
    roi = {"axis": 2, "index": 39, "bbox": [[36, 46], [48, 58]]}
    x, y, width, height = locator_rectangle_xywh(roi)
    assert (x, y, width, height) == (35.5, 47.5, 10.0, 10.0)
    # After imshow(slice.T, origin='lower'), plot-x is other[0]=x and
    # plot-y is other[1]=y, so the box covers voxel centers 36..45 and 48..57.
    assert x + 0.5 == roi["bbox"][0][0]
    assert y + 0.5 == roi["bbox"][1][0]
    assert width == roi["bbox"][0][1] - roi["bbox"][0][0]
    assert height == roi["bbox"][1][1] - roi["bbox"][1][0]


def test_locator_rectangle_coronal_and_sagittal_bbox_order():
    coronal = {"axis": 1, "index": 58, "bbox": [[56, 66], [48, 58]]}
    assert locator_rectangle_xywh(coronal) == (55.5, 47.5, 10.0, 10.0)
    sagittal = {"axis": 0, "index": 26, "bbox": [[19, 29], [33, 43]]}
    assert locator_rectangle_xywh(sagittal) == (18.5, 32.5, 10.0, 10.0)


def test_frozen_yaml_boxes_are_10x10():
    yaml_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "paper_eval"
        / "stanford_fixel_rois.yaml"
    )
    rois = load_rois(str(yaml_path))
    assert [r["name"] for r in rois] == [
        "callosal_crossing",
        "corona_radiata_crossing",
        "gyral_blade",
    ]
    assert [int(r["axis"]) for r in rois] == [2, 1, 0]
    for roi in rois:
        (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
        assert b0hi - b0lo == 10
        assert b1hi - b1lo == 10


def test_centered_window_clamps_to_volume():
    assert _centered_window(41, 10, 76) == (36, 46)
    assert _centered_window(2, 10, 76) == (0, 10)
    assert _centered_window(74, 10, 76) == (66, 76)


def test_roi_to_cube_and_orthogonal_plane_faces():
    roi = {
        "name": "callosal_crossing",
        "axis": 2,
        "index": 41,
        "bbox": [[36, 46], [52, 62]],
    }
    cube = roi_to_cube(roi, (80, 106, 76))
    assert cube == ((36, 46), (52, 62), (36, 46))
    xy = plane_roi(cube, 2, "xy")
    assert xy["axis"] == 2 and xy["index"] == 41
    assert xy["bbox"] == [[36, 46], [52, 62]]
    xz = plane_roi(cube, 1, "xz")
    assert xz["axis"] == 1 and xz["index"] == 57
    assert xz["bbox"] == [[36, 46], [36, 46]]
    yz = plane_roi(cube, 0, "yz")
    assert yz["axis"] == 0 and yz["index"] == 41
    assert yz["bbox"] == [[52, 62], [36, 46]]


def test_triplanar_faces_are_10x10():
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(80, 106, 76, 3)).astype(np.float32)
    yaml_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "paper_eval"
        / "stanford_fixel_rois.yaml"
    )
    for roi in load_rois(str(yaml_path)):
        cube = roi_to_cube(roi, vol.shape[:3])
        for axis, _name in TRIPLANAR_PLANES:
            sl = roi_slice(vol, plane_roi(cube, axis))
            assert sl.shape == (10, 10, 3)


def test_score_cube_requires_mean_fa_and_wm_fraction():
    low = np.full((10, 10, 10), 0.2, dtype=np.float32)
    assert score_cube(low) is None
    mixed = np.full((10, 10, 10), 0.25, dtype=np.float32)
    mixed[:8] = 0.5  # 80% WM, mean FA = 0.8*0.5 + 0.2*0.25 = 0.45
    scored = score_cube(mixed, wm_frac_min=0.80, fa_mean_min=0.3)
    assert scored is not None
    score, stats = scored
    assert stats["wm_frac"] == 0.8
    assert stats["mean_fa"] > 0.3
    sparse = np.full((10, 10, 10), 0.5, dtype=np.float32)
    sparse[1:] = 0.1  # only 10% WM
    assert score_cube(sparse, wm_frac_min=0.80) is None


def test_apply_wm_to_panel_zeros_outside_mask():
    bg = np.ones((4, 4), dtype=np.float32)
    dirs = np.ones((4, 4, 3, 3), dtype=np.float32)
    vals = np.ones((4, 4, 3), dtype=np.float32)
    wm = np.zeros((4, 4), dtype=bool)
    wm[1:3, 1:3] = True
    bg_out, dirs_out, vals_out = apply_wm_to_panel(bg, dirs, vals, wm)
    assert bg_out[0, 0] == 0.0
    assert bg_out[1, 1] == 1.0
    assert vals_out[0, 0, 0] == 0.0
    assert vals_out[1, 1, 0] == 1.0
    np.testing.assert_array_equal(dirs_out, dirs)


def test_apply_wm_to_panel_none_is_noop():
    bg = np.ones((4, 4), dtype=np.float32)
    dirs = np.ones((4, 4, 3, 3), dtype=np.float32)
    vals = np.ones((4, 4, 3), dtype=np.float32)
    bg_out, dirs_out, vals_out = apply_wm_to_panel(bg, dirs, vals, None)
    np.testing.assert_array_equal(bg_out, bg)
    np.testing.assert_array_equal(dirs_out, dirs)
    np.testing.assert_array_equal(vals_out, vals)


def test_unmasked_figure_filename_does_not_collide_with_wm():
    from paper_eval.plot_fixels_unmasked import unmasked_figure_filename

    fname = unmasked_figure_filename("callosal_crossing")
    assert fname == "stanford_fixels_callosal_crossing_unmasked.png"
    assert fname != "stanford_fixels_callosal_crossing.png"


def test_load_brain_plot_mask_errors_if_missing(tmp_path):
    from paper_eval.plot_fixels_unmasked import load_brain_plot_mask

    with pytest.raises(FileNotFoundError, match="Brain mask required"):
        load_brain_plot_mask(str(tmp_path))


def test_load_brain_plot_mask_reads_noisy_brain_not_wm(tmp_path):
    from paper_eval.plot_fixels_unmasked import load_brain_plot_mask

    dti = tmp_path / "dti" / "noisy"
    dti.mkdir(parents=True)
    brain = np.array([[[True, False]]], dtype=np.uint8)
    wm = np.array([[[False, True]]], dtype=np.uint8)
    np.save(dti / "brain_mask.npy", brain)
    np.save(dti / "wm_mask.npy", wm)
    loaded = load_brain_plot_mask(str(tmp_path))
    np.testing.assert_array_equal(loaded, brain.astype(bool))
    assert not np.array_equal(loaded, wm.astype(bool))
