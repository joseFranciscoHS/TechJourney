import ast
from pathlib import Path

import numpy as np
import pytest

from paper_eval import plot_dbrain_qualitative, plot_wave_a_figures, render_arch_figures
from paper_eval.paper_tables import MAIN_IDS, TEX, load_table
from restormer_hybrid_rgs.restormer_arch_2d import Restormer2D
from utils.data import normalize_spatial_dimensions_with_params
from utils.sequential_windows import sequential_edge_targets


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


def test_pipeline_labels_match_method():
    labels = render_arch_figures.pipeline_labels()
    drawn = labels["loss_mask"] + " " + labels["target_name"]
    assert labels["loss_mask"] == r"$m_i = 1$"
    assert "noisy" in labels["target_name"]
    assert "Ground Truth" not in drawn
    svg = Path(render_arch_figures.OUT / "hybrid_rgs_description.svg")
    if svg.is_file():
        text = svg.read_text()
        assert "Ground Truth" not in text
        assert "m_i = 1" in text or r"$m_i = 1$" in text


def test_sequential_marks_match_sampler():
    marks = render_arch_figures.sequential_marks(16, 5, 4)
    assert marks == [0, 1, 2, 3]
    assert 15 not in marks
    assert list(sequential_edge_targets(16, 5, 4)) == marks


def test_diagrams_match_models():
    specs = render_arch_figures.diagram_specs()
    model = Restormer2D()
    film = [name for name, _ in model.named_modules() if "film" in name.lower()]
    assert specs["restormer2d"]["film_layers"] == 0
    assert film == []
    assert specs["drcnet3d"]["base_filters"] == 32
    assert specs["restormer3d"]["dim"] == 12
    assert specs["plain_cnn2d"]["conv_layers"] == 3
    assert specs["res_cnn2d"]["residual_blocks"] == 2


def test_maps_ignore_background():
    rng = np.random.default_rng(0)
    ref = rng.random((20, 20))
    arm = ref + 0.01 * rng.standard_normal(ref.shape)
    mask = np.zeros(ref.shape, bool)
    mask[5:15, 5:15] = True
    before = (
        plot_dbrain_qualitative.map_limits(ref, mask),
        plot_dbrain_qualitative.map_limits(ref, mask, error_of=arm),
    )
    ref[~mask], arm[~mask] = 99.0, -99.0
    assert before == (
        plot_dbrain_qualitative.map_limits(ref, mask),
        plot_dbrain_qualitative.map_limits(ref, mask, error_of=arm),
    )


def test_fonts_are_readable():
    source = Path(render_arch_figures.__file__).read_text()
    sizes = [
        float(token)
        for token in __import__("re").findall(r"fontsize\s*=\s*([0-9.]+)", source)
    ]
    assert sizes and min(sizes) >= 7


def test_every_float_is_referenced():
    tex = TEX.read_text()
    labels = __import__("re").findall(r"\\label\{((?:fig|tab):[^}]+)\}", tex)
    missing = []
    for label in labels:
        if f"\\ref{{{label}}}" in tex:
            continue
        prefix, name = label.split(":", 1)
        ranged = False
        for other in labels:
            if other == label or not other.startswith(prefix + ":"):
                continue
            if (
                f"\\ref{{{other}}}--\\ref{{{label}}}" in tex
                or f"\\ref{{{label}}}--\\ref{{{other}}}" in tex
            ):
                ranged = True
                break
        if not ranged:
            missing.append(label)
    assert missing == []
