import ast
from pathlib import Path

import numpy as np
import pytest

from paper_eval import plot_dbrain_qualitative, plot_wave_a_figures
from paper_eval.paper_tables import MAIN_IDS, load_table
from utils.data import normalize_spatial_dimensions_with_params


def test_plot_script_has_no_literals():
    tree = ast.parse(Path(plot_wave_a_figures.__file__).read_text())
    # Plot styling may have scalar dimensions, but metric vectors are not literals.
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
            assert not all(
                isinstance(item, ast.Constant) and isinstance(item.value, float)
                for item in node.elts
            )
    assert plot_wave_a_figures.load_table is load_table


def test_pareto_needs_measured_time():
    table = load_table()
    points, references = plot_wave_a_figures.pareto_data(table)
    assert len(points) == 6
    assert set(references) == {"MP-PCA", "Patch2Self", "MD-S2S"}
    table[MAIN_IDS[4]]["sec_per_volume"] = ""
    points, _ = plot_wave_a_figures.pareto_data(table)
    assert len(points) == 5
    assert "DRCNet3D" not in {point[0] for point in points}


def test_per_gradient_roi_is_scale_free():
    raw = np.array([[[[0, 0, 0], [8, 0.1, 0.4], [4, 10, 20], [3, 5, 0]]]])
    expected = [[[False, False, True, True]]]
    for scale in (1, 1000):
        normalized, _ = normalize_spatial_dimensions_with_params(raw * scale)
        roi = plot_dbrain_qualitative.per_gradient_roi(
            normalized, nb0=1, threshold=0.02
        )
        np.testing.assert_array_equal(roi, expected)


def test_wrong_arm_raises(monkeypatch):
    gt = np.array([[[[1.0, 0.8], [0.6, 0.2]]]])
    roi = np.ones(gt.shape[:-1], dtype=bool)
    monkeypatch.setattr(plot_dbrain_qualitative, "ROI_VOXELS", 2)
    table = {"arm": {"psnr_roi": "20.0"}}
    pred = gt - 0.1
    result = plot_dbrain_qualitative.check_arm("arm", pred, gt, roi, table)
    np.testing.assert_allclose(result, [0.01, 0.01])
    with pytest.raises(ValueError, match="figure_arm_mismatch arm"):
        plot_dbrain_qualitative.check_arm("arm", pred * 0.8, gt, roi, table)
    roi[0, 0, 0] = False
    with pytest.raises(ValueError, match="shape or ROI"):
        plot_dbrain_qualitative.check_arm("arm", pred, gt, roi, table)
