import ast
import os
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from p2s.exact_ols import patch2self_exact

ROOT = Path(__file__).resolve().parents[1]
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
REAL_BM = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"


def phantom(n_dirs=14, sigma=0.03):
    rng = np.random.default_rng(0)
    shape = (16, 16, 12)
    v = rng.standard_normal((n_dirs, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    decay = np.exp(-3 * rng.uniform(0, 0.25, shape + (3,)) @ (v.T**2))
    clean = rng.uniform(0.3, 0.7, shape)[..., None] * decay
    return clean, clean + sigma * rng.standard_normal(clean.shape)


def test_exact_matches_sklearn():
    _, noisy = phantom()
    x = noisy.reshape(-1, 14)
    want = [
        LinearRegression().fit(np.delete(x, g, 1), x[:, g]).predict(np.delete(x, g, 1))
        for g in range(14)
    ]
    np.testing.assert_allclose(
        patch2self_exact(noisy).reshape(-1, 14), np.stack(want, 1), atol=1e-8
    )


def test_own_volume_is_never_used():
    _, noisy = phantom()
    bumped = noisy.copy()
    bumped[3, 4, 5, 7] += 1.0
    change = patch2self_exact(bumped)[3, 4, 5, 7] - patch2self_exact(noisy)[3, 4, 5, 7]
    assert (
        abs(change) < 0.05
    )  # only through the fitted weights; an identity map gives 1.0


def test_mean_is_preserved():
    _, noisy = phantom()
    denoised = patch2self_exact(noisy)
    np.testing.assert_allclose(
        denoised.mean(axis=(0, 1, 2)), noisy.mean(axis=(0, 1, 2)), atol=1e-10
    )


def test_last_direction_is_not_a_copy():
    clean, noisy = phantom()
    last = patch2self_exact(noisy)[..., 13]
    assert np.argmin([np.mean((last - clean[..., g]) ** 2) for g in range(14)]) == 13


def test_ill_conditioned_raises():
    _, noisy = phantom()
    noisy[..., 1] = noisy[..., 0]
    with pytest.raises(ValueError, match="p2s_ill_conditioned"):
        patch2self_exact(noisy)


def _calls_dipy_patch2self(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "dipy.denoise.patch2self"
        ):
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "patch2self":
                return True
            if isinstance(func, ast.Attribute) and func.attr == "patch2self":
                return True
    return False


def test_no_dipy_patch2self():
    hits = [
        str(path.relative_to(ROOT))
        for folder in (ROOT / "src", ROOT / "experiments")
        for path in folder.rglob("*.py")
        if _calls_dipy_patch2self(path)
    ]
    assert hits == []


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to score exact Patch2Self on D-Brain",
)
@pytest.mark.skipif(
    not REAL_NII.exists(), reason="D-Brain data is gitignored; local only"
)
def test_real_sigma_010():
    from paper_eval.dbrain_dti_rows import load_inventory, load_reference
    from paper_eval.dbrain_image_rows import load_arm_dwi01, load_image_inventory
    from paper_eval.dti_metrics import evaluate_dti_canonical
    from utils.eval_protocol import evaluate_image_canonical

    inv = load_image_inventory(ROOT / "experiments" / "dbrain_image_rows.yaml")
    row = next(item for item in inv["rows"] if item["id"] == "p2s_s010")
    dti_inv = load_inventory(ROOT / "experiments" / "dbrain_dti_rows.yaml")
    ref = load_reference(dti_inv["reference"], ROOT)
    dwi01 = load_arm_dwi01(row, ref, ROOT)
    image = evaluate_image_canonical(
        dwi01,
        ref.gt_full01[..., ref.nb0 :],
        roi_threshold=ref.roi_threshold,
        n_volumes=dwi01.shape[-1],
    )
    assert image["variants"]["clip"]["roi"]["psnr"] == pytest.approx(25.511, abs=0.001)
    dti = evaluate_dti_canonical(
        dwi01,
        ref.gt_full01,
        ref.norm_params,
        ref.bvals,
        ref.bvecs,
        nb0=ref.nb0,
        roi_threshold=ref.roi_threshold,
    )
    assert dti["fa_mae"] == pytest.approx(0.0602, abs=0.0001)
