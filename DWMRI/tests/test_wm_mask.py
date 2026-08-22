"""Tests for DIPY FA>0.3 white-matter masking on the Stanford crop."""

import numpy as np

from paper_eval.wm_mask import (
    DEFAULT_FA_THR,
    MEDIAN_RADIUS,
    NUMPASS,
    VOL_IDX,
    bvecs_as_n_by_3,
    compute_brain_and_wm_mask,
    load_dti_maps,
    load_shared_brain_mask,
    save_dti_maps,
    white_matter_from_fa,
)


def test_white_matter_strictly_greater_than_threshold():
    fa = np.array([0.29, 0.30, 0.31], dtype=np.float32)
    wm = white_matter_from_fa(fa, fa_thr=0.3)
    np.testing.assert_array_equal(wm, [False, False, True])


def test_advisor_median_otsu_constants():
    assert DEFAULT_FA_THR == 0.3
    assert MEDIAN_RADIUS == 4
    assert NUMPASS == 2
    assert tuple(VOL_IDX) == (0,)


def test_bvecs_fsl_3xv_and_vx3():
    vx3 = np.arange(12, dtype=np.float64).reshape(4, 3)
    np.testing.assert_array_equal(bvecs_as_n_by_3(vx3), vx3)
    np.testing.assert_array_equal(bvecs_as_n_by_3(vx3.T), vx3)


def test_compute_uses_advisor_median_otsu_kwargs(monkeypatch):
    captured: dict = {}

    def fake_otsu(data, vol_idx=None, median_radius=None, numpass=None):
        captured["vol_idx"] = list(vol_idx)
        captured["median_radius"] = median_radius
        captured["numpass"] = numpass
        mask = np.ones(data.shape[:3], dtype=bool)
        mask[0, 0, 0] = False
        return data, mask

    class _Fit:
        def __init__(self, shape):
            fa = np.zeros(shape, dtype=np.float32)
            fa[1:, 1:, 1:] = 0.4
            fa[2, 2, 2] = 0.2
            self.fa = fa

    class _Model:
        def __init__(self, gtab):
            self.gtab = gtab

        def fit(self, data, mask=None):
            captured["fit_mask"] = np.asarray(mask, dtype=bool)
            return _Fit(data.shape[:3])

    monkeypatch.setattr("paper_eval.wm_mask.median_otsu", fake_otsu)
    monkeypatch.setattr("paper_eval.wm_mask.dti.TensorModel", _Model)
    monkeypatch.setattr(
        "paper_eval.wm_mask.gradient_table", lambda bvals, bvecs=None: "gtab"
    )

    data = np.ones((4, 4, 4, 3), dtype=np.float32)
    bvals = np.array([0.0, 1000.0, 1000.0])
    bvecs = np.eye(3)
    maps = compute_brain_and_wm_mask(data, bvals, bvecs)

    assert captured["vol_idx"] == [0]
    assert captured["median_radius"] == 4
    assert captured["numpass"] == 2
    assert maps["brain_mask"].shape == (4, 4, 4)
    assert not maps["brain_mask"][0, 0, 0]
    assert not maps["wm_mask"][2, 2, 2]  # FA 0.2
    assert maps["wm_mask"][1, 1, 1]  # FA 0.4 inside brain
    assert maps["fa"][0, 0, 0] == 0.0  # zeroed outside brain


def test_save_and_load_dti_maps(tmp_path):
    maps = {
        "fa": np.array([[[0.1, 0.4]]], dtype=np.float32),
        "brain_mask": np.array([[[True, True]]]),
        "wm_mask": np.array([[[False, True]]]),
    }
    save_dti_maps(str(tmp_path), maps)
    loaded = load_dti_maps(str(tmp_path))
    np.testing.assert_allclose(loaded["fa"], maps["fa"])
    np.testing.assert_array_equal(loaded["brain_mask"], maps["brain_mask"])
    np.testing.assert_array_equal(loaded["wm_mask"], maps["wm_mask"])


def test_load_shared_brain_mask_writes_shared_copy(tmp_path):
    maps = {
        "fa": np.array([[[0.1, 0.4]]], dtype=np.float32),
        "brain_mask": np.array([[[True, True]]]),
        "wm_mask": np.array([[[False, True]]]),
    }
    save_dti_maps(str(tmp_path / "dti" / "noisy"), maps)
    mask = load_shared_brain_mask(str(tmp_path), source_arm="noisy")
    np.testing.assert_array_equal(mask, maps["brain_mask"])
    assert not np.array_equal(mask, maps["wm_mask"])
    shared = np.load(tmp_path / "dti" / "shared_brain_mask.npy").astype(bool)
    np.testing.assert_array_equal(shared, maps["brain_mask"])
