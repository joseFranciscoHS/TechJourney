"""Tests for CSD mask-mode / output-subdir isolation."""

import os

import numpy as np

from paper_eval.csd_fixels import main, output_roots, resolve_shared_mask
from paper_eval.wm_mask import save_dti_maps


def _write_noisy_dti(study_root):
    maps = {
        "fa": np.array([[[0.1, 0.4]]], dtype=np.float32),
        "brain_mask": np.array([[[True, True]]]),
        "wm_mask": np.array([[[False, True]]]),
    }
    save_dti_maps(os.path.join(str(study_root), "dti", "noisy"), maps)
    return maps


def _write_stub_arm(study_root, arm="noisy"):
    arm_dir = study_root / "arrays" / arm
    arm_dir.mkdir(parents=True)
    np.save(arm_dir / f"denoised_{arm}.npy", np.ones((2, 2, 2, 3), np.float32))
    np.savetxt(arm_dir / "bvals", [0.0, 1000.0, 1000.0])
    np.savetxt(arm_dir / "bvecs", np.eye(3))


def test_output_roots_csd_brain_is_not_default_csd(tmp_path):
    csd_root, proxy_root = output_roots(str(tmp_path), "csd_brain", "proxy_brain")
    assert csd_root == str(tmp_path / "csd_brain")
    assert proxy_root == str(tmp_path / "proxy_brain")
    default_csd, default_proxy = output_roots(str(tmp_path))
    assert default_csd == str(tmp_path / "csd")
    assert default_proxy == str(tmp_path / "proxy")


def test_resolve_shared_mask_brain_selects_brain_not_wm(tmp_path):
    maps = _write_noisy_dti(tmp_path)
    mask = resolve_shared_mask(
        str(tmp_path), str(tmp_path / "arrays"), ["noisy"], "brain"
    )
    np.testing.assert_array_equal(mask, maps["brain_mask"])
    assert not np.array_equal(mask, maps["wm_mask"])


def test_resolve_shared_mask_wm_selects_wm_not_brain(tmp_path):
    maps = _write_noisy_dti(tmp_path)
    mask = resolve_shared_mask(str(tmp_path), str(tmp_path / "arrays"), ["noisy"], "wm")
    np.testing.assert_array_equal(mask, maps["wm_mask"])
    assert not np.array_equal(mask, maps["brain_mask"])


def test_csd_subdir_does_not_write_under_default_csd(tmp_path, monkeypatch):
    _write_stub_arm(tmp_path)
    _write_noisy_dti(tmp_path)
    written = []

    def fake_run(arrays_root, csd_root, arm, mask=None):
        written.append(csd_root)
        os.makedirs(os.path.join(csd_root, arm), exist_ok=True)
        return {}

    monkeypatch.setattr("paper_eval.csd_fixels.run_csd_for_arm", fake_run)
    main(
        [
            "--study-root",
            str(tmp_path),
            "--arms",
            "noisy",
            "--mask-mode",
            "brain",
            "--csd-subdir",
            "csd_brain",
            "--skip-proxy",
        ]
    )
    assert written == [str(tmp_path / "csd_brain")]
    assert (tmp_path / "csd_brain" / "noisy").is_dir()
    assert not (tmp_path / "csd").exists()
