"""Image protocol v2: clip is the primary number, rescale is the appendix variant."""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from paper_eval.baselines.mppca_run import run_mppca
from paper_eval.summarize_registry import _flatten
from utils.eval_protocol import (
    canonical_metrics_policy,
    evaluate_image_canonical,
    primary_metrics,
    save_image_metrics,
)
from utils.sequential_windows import SEQUENTIAL_WINDOW_POLICY

ROOT = Path(__file__).resolve().parents[1]


def _phantom(shape=(16, 16, 14, 6)):
    """Tissue block spanning [0, 1]; the ROI bbox is 8^3 so the SSIM window (7) fits."""
    gt = np.zeros(shape)
    ramp = np.linspace(0.2, 1.0, 512).reshape(8, 8, 8)
    gt[4:12, 4:12, 3:11, :] = ramp[..., None]
    return gt


def test_affine_offset_rescale_hides_error_clip_reports_it():
    gt = _phantom()
    native = 0.9 * gt + 0.05  # gain + background offset, stays inside [0, 1]
    out = evaluate_image_canonical(native, gt, roi_threshold=0.02, n_volumes=6)
    clip = out["variants"]["clip"]["full"]
    assert clip["mse"] == pytest.approx(np.mean((0.05 - 0.1 * gt) ** 2), rel=1e-4)
    assert out["variants"]["rescale_per_volume"]["full"]["psnr"] > 80.0
    assert out["primary_postprocess"] == "clip"
    full, _roi = primary_metrics(out)
    assert full["mse"] == pytest.approx(clip["mse"])


def test_single_outlier_voxel_collapses_rescale_not_clip():
    # float32 so the clip of an in-range ROI is bit-identical (protocol casts to float32).
    gt = _phantom().astype(np.float32)
    native = gt.copy()
    native[0, 0, 0, :] = np.float32(5.0)  # background, outside the ROI, every volume
    out = evaluate_image_canonical(native, gt, roi_threshold=0.02, n_volumes=6)
    assert out["variants"]["clip"]["roi"]["psnr"] == float("inf")
    assert out["variants"]["rescale_per_volume"]["roi"]["psnr"] < 15.0


def test_volume_spanning_unit_range_is_policy_invariant():
    gt = _phantom()
    rng = np.random.default_rng(0)
    native = np.clip(gt + rng.normal(0, 0.02, gt.shape), 0.0, 1.0)
    for v in range(native.shape[-1]):
        native[0, 0, 0, v] = 0.0
        native[0, 0, 1, v] = 1.0
    out = evaluate_image_canonical(native, gt, roi_threshold=0.02, n_volumes=6)
    clip, resc = out["variants"]["clip"], out["variants"]["rescale_per_volume"]
    assert clip["full"]["psnr"] == pytest.approx(resc["full"]["psnr"], abs=1e-3)
    assert clip["roi"]["psnr"] == pytest.approx(resc["roi"]["psnr"], abs=1e-3)


def test_rejects_zvxy_layout():
    zvxy = np.transpose(_phantom(), (2, 3, 0, 1))  # MD-S2S layout, last axis = Y
    with pytest.raises(ValueError, match="image_eval_layout"):
        evaluate_image_canonical(zvxy, zvxy, roi_threshold=0.02, n_volumes=6)


@pytest.mark.parametrize(
    ("native", "ref", "kwargs", "match"),
    [
        (
            np.zeros((4, 4, 4, 3)),
            np.zeros((4, 4, 4, 2)),
            {"roi_threshold": 0.02, "n_volumes": 2},
            "image_eval_shape_mismatch",
        ),
        (
            np.full((4, 4, 4, 2), np.nan),
            np.full((4, 4, 4, 2), 0.5),
            {"roi_threshold": 0.02, "n_volumes": 2},
            "image_eval_non_finite_output",
        ),
        (
            np.full((4, 4, 4, 2), 0.5),
            np.full((4, 4, 4, 2), 0.5),
            {"roi_threshold": None, "n_volumes": 2},
            "image_eval_requires_roi_threshold",
        ),
        (
            np.zeros((4, 4, 4, 2)),
            np.zeros((4, 4, 4, 2)),
            {"roi_threshold": 0.02, "n_volumes": 2},
            "image_eval_empty_roi",
        ),
    ],
)
def test_rejects_invalid_inputs(native, ref, kwargs, match):
    with pytest.raises(ValueError, match=match):
        evaluate_image_canonical(native, ref, **kwargs)


def test_save_image_metrics_primary_is_clip(tmp_path):
    gt = _phantom()
    native = 0.9 * gt + 0.05
    image = evaluate_image_canonical(native, gt, roi_threshold=0.02, n_volumes=6)
    save_image_metrics(image, str(tmp_path))
    written = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    written_roi = json.loads(
        (tmp_path / "metrics_roi.json").read_text(encoding="utf-8")
    )
    stored = json.loads((tmp_path / "image_metrics.json").read_text(encoding="utf-8"))
    assert written["psnr"] == pytest.approx(image["variants"]["clip"]["full"]["psnr"])
    assert written_roi["mse"] == pytest.approx(image["variants"]["clip"]["roi"]["mse"])
    assert stored["image_protocol_version"] == 2
    assert stored["primary_postprocess"] == "clip"


def test_canonical_metrics_policy_records_ignored_flags():
    policy = canonical_metrics_policy(
        reference_name="clean_gt",
        roi_threshold=0.02,
        ignored_flags={
            "rescale_to_01": True,
            "rescale_mode": "per_volume",
            "clip_to_range": True,
        },
    )
    assert policy["rescale_to_01"] is False
    assert policy["rescale_mode"] == "none"
    assert policy["clip_to_range"] is True
    assert policy["primary_postprocess"] == "clip"
    assert policy["image_protocol_version"] == 2
    assert policy["postprocess_variants"] == ["clip", "rescale_per_volume"]
    assert policy["ignored_config_flags"]["rescale_to_01"] is True
    assert policy["metrics_roi_threshold"] == 0.02


def test_run_mppca_metrics_json_is_clip_variant(tmp_path):
    gt = _phantom((12, 12, 12, 10)).astype(np.float32)
    rng = np.random.default_rng(1)
    noisy = np.clip(gt + 0.05 + rng.normal(0, 0.02, gt.shape), 0, 1).astype(np.float32)
    run_mppca(noisy, gt, str(tmp_path), patch_radius=2)
    native = np.load(tmp_path / "denoised_native.npy")
    expected = evaluate_image_canonical(native, gt, roi_threshold=0.02, n_volumes=10)
    clip_psnr = expected["variants"]["clip"]["full"]["psnr"]
    rescale_psnr = expected["variants"]["rescale_per_volume"]["full"]["psnr"]
    assert abs(clip_psnr - rescale_psnr) > 0.5
    written = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert written["psnr"] == pytest.approx(clip_psnr, abs=1e-6)
    policy = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))[
        "metrics_policy"
    ]
    assert policy["primary_postprocess"] == "clip" and policy["rescale_to_01"] is False


PRODUCERS = (
    "src/drcnet_hybrid_rgs/run.py",
    "src/restormer_hybrid_rgs/run.py",
    "src/drcnet_hybrid_rgs/run2d_hybrid.py",
    "src/restormer_hybrid_rgs/run2d_hybrid.py",
    "src/p2s/run.py",
    "src/paper_eval/baselines/mppca_run.py",
    "src/mds2s/run.py",
)
ALLOWED_LEGACY = {
    "src/paper_eval/cascade_mppca.py": "DL->MP-PCA cascade study, not a D-Brain table row",
    "src/paper_eval/sequential_edge_report.py": (
        "edge versus interior PSNR on one shared Omega_ROI^eval; not a table producer"
    ),
}


def _calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        n.func.id if isinstance(n.func, ast.Name) else n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
    }


@pytest.mark.parametrize("rel", PRODUCERS)
def test_table_producers_use_canonical_image_metrics(rel):
    calls = _calls(ROOT / rel)
    assert {"evaluate_image_canonical", "save_image_metrics"} <= calls
    assert not calls & {"compute_metrics", "apply_reconstruction_eval_protocol"}


def _load_collect():
    path = ROOT / "experiments" / "collect_paper_artifacts.py"
    spec = importlib.util.spec_from_file_location("_collect_paper_artifacts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_labels_image_policy(tmp_path):
    collect = _load_collect()
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "metrics.json").write_text(
        json.dumps({"psnr": 23.9, "ssim": 0.4, "mse": 0.01}), encoding="utf-8"
    )
    (legacy / "metrics_roi.json").write_text(
        json.dumps({"psnr": 26.9, "ssim": 0.5, "mse": 0.002}), encoding="utf-8"
    )
    (legacy / "run_manifest.json").write_text(
        json.dumps(
            {
                "config": {"dataset": "dbrain"},
                "metrics_policy": {
                    "rescale_to_01": True,
                    "rescale_mode": "per_volume",
                    "clip_to_range": True,
                },
            }
        ),
        encoding="utf-8",
    )
    gt = _phantom()
    image = evaluate_image_canonical(
        0.9 * gt + 0.05, gt, roi_threshold=0.02, n_volumes=6
    )
    v2 = tmp_path / "v2"
    v2.mkdir()
    save_image_metrics(image, str(v2))
    rows = {
        Path(r["metrics_relpath"]).parts[0]: r for r in collect._metric_rows(tmp_path)
    }
    assert rows["legacy"]["image_postprocess"] == "rescale_per_volume"
    assert rows["legacy"]["image_protocol_version"] is None
    assert rows["legacy"]["psnr"] == 23.9
    assert rows["legacy"]["psnr_rescale"] is None
    clip = image["variants"]["clip"]["full"]["psnr"]
    rescale = image["variants"]["rescale_per_volume"]["full"]["psnr"]
    assert rows["v2"]["image_protocol_version"] == 2
    assert rows["v2"]["image_postprocess"] == "clip"
    assert rows["v2"]["psnr"] == pytest.approx(clip)
    assert rows["v2"]["psnr_rescale"] == pytest.approx(rescale)


def test_summarize_registry_labels_image_policy():
    gt = _phantom()
    image = evaluate_image_canonical(
        0.9 * gt + 0.05, gt, roi_threshold=0.02, n_volumes=6
    )
    clip = image["variants"]["clip"]
    legacy = _flatten(
        [
            {
                "quality_metrics_full": {"psnr": 23.9},
                "quality_metrics_roi": {"psnr": 26.9},
                "metrics_policy": {
                    "rescale_to_01": True,
                    "rescale_mode": "per_volume",
                    "clip_to_range": True,
                },
            }
        ]
    )
    assert legacy[0]["image_postprocess"] == "rescale_per_volume"
    assert legacy[0]["image_protocol_version"] is None
    assert legacy[0]["psnr"] == 23.9
    current = _flatten(
        [
            {
                "quality_metrics_full": clip["full"],
                "quality_metrics_roi": clip["roi"],
                "image_metrics": image,
            }
        ]
    )
    assert current[0]["image_protocol_version"] == 2
    assert current[0]["image_postprocess"] == "clip"
    assert current[0]["psnr"] == pytest.approx(clip["full"]["psnr"])
    assert current[0]["psnr_rescale"] == pytest.approx(
        image["variants"]["rescale_per_volume"]["full"]["psnr"]
    )


def _write_collect_dir(root, name, sampling_mode, window_policy, psnr_roi):
    out = root / name
    out.mkdir()
    payload = {"psnr": psnr_roi, "ssim": 0.5, "mse": 0.002}
    (out / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    (out / "metrics_roi.json").write_text(json.dumps(payload), encoding="utf-8")
    (out / "dti_metrics.json").write_text(
        json.dumps(
            {
                "fa_mae": 0.2,
                "md_mae": 1e-4,
                "ad_mae": 1e-4,
                "rd_mae": 1e-4,
                "dti_protocol_version": 2,
            }
        ),
        encoding="utf-8",
    )
    config = {"dataset": "dbrain", "sampling_mode": sampling_mode}
    if window_policy is not None:
        config["window_policy"] = window_policy
    (out / "run_manifest.json").write_text(
        json.dumps({"config": config}), encoding="utf-8"
    )


def test_collect_blanks_stale_sequential_rows(tmp_path):
    collect = _load_collect()
    _write_collect_dir(tmp_path, "seq_legacy", "sequential", None, 23.6)
    _write_collect_dir(tmp_path, "seq_v2", "sequential", SEQUENTIAL_WINDOW_POLICY, 26.0)
    _write_collect_dir(tmp_path, "rgs", "rgs", None, 26.93)
    rows = {
        Path(row["metrics_relpath"]).parts[0]: row
        for row in collect._metric_rows(tmp_path)
    }
    assert rows["seq_legacy"]["psnr_roi"] is None
    assert rows["seq_legacy"]["psnr"] is None
    assert rows["seq_legacy"]["fa_mae"] is None
    assert rows["seq_v2"]["psnr_roi"] == 26.0
    assert rows["seq_v2"]["fa_mae"] == 0.2
    assert rows["rgs"]["psnr_roi"] == 26.93
    registry = tmp_path / "registry.jsonl"
    registry.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                {
                    "sampling_mode": "sequential",
                    "sampling_config": {},
                    "control_metrics": {"sec_per_volume": 3.7},
                },
                {
                    "sampling_mode": "sequential",
                    "sampling_config": {"window_policy": SEQUENTIAL_WINDOW_POLICY},
                    "control_metrics": {"sec_per_volume": 4.1},
                },
                {
                    "sampling_mode": "rgs",
                    "sampling_config": {},
                    "control_metrics": {"sec_per_volume": 34.1},
                },
            )
        ),
        encoding="utf-8",
    )
    registry_rows = collect._registry_rows(registry)
    assert registry_rows[0]["sec_per_volume"] is None
    assert registry_rows[1]["sec_per_volume"] == 4.1
    assert registry_rows[2]["sec_per_volume"] == 34.1


def test_summarize_registry_blanks_stale_sequential():
    def record(sampling_mode, window_policy, psnr_roi, sec_per_volume):
        config = {}
        if window_policy is not None:
            config["window_policy"] = window_policy
        return {
            "sampling_mode": sampling_mode,
            "sampling_config": config,
            "quality_metrics_full": {"psnr": psnr_roi},
            "quality_metrics_roi": {"psnr": psnr_roi},
            "control_metrics": {"sec_per_volume": sec_per_volume},
            "dti_metrics": {
                "fa_mae": 0.2,
                "md_mae": 1e-4,
                "dti_protocol_version": 2,
            },
        }

    rows = _flatten(
        [
            record("sequential", None, 23.6, 3.7),
            record("sequential", SEQUENTIAL_WINDOW_POLICY, 26.0, 4.1),
            record("rgs", None, 26.93, 34.1),
        ]
    )
    assert rows[0]["psnr_roi"] is None
    assert rows[0]["sec_per_volume"] is None
    assert rows[0]["fa_mae"] is None
    assert rows[1]["psnr_roi"] == 26.0
    assert rows[1]["sec_per_volume"] == 4.1
    assert rows[1]["fa_mae"] == 0.2
    assert rows[2]["psnr_roi"] == 26.93
    assert rows[2]["sec_per_volume"] == 34.1


def test_no_new_legacy_image_metric_paths():
    offenders = {
        str(p.relative_to(ROOT))
        for p in (ROOT / "src").rglob("*.py")
        if p.name != "eval_protocol.py"
        and "apply_reconstruction_eval_protocol" in _calls(p)
    }
    assert offenders <= set(ALLOWED_LEGACY), offenders - set(ALLOWED_LEGACY)
