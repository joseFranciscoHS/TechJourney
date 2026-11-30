"""MD-S2S evaluation layout: (X, Y, Z, V) crop, native export, checkpoint, MC dropout."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mds2s.evaluation import (
    MC_DROPOUT_SUBDIR,
    export_mds2s_arm,
    resolve_reconstruct_checkpoint,
    xyzv_to_zvxy,
    zvxy_to_xyzv,
)
from mds2s.model import Self2self
from mds2s.reconstruction import enable_mc_dropout, reconstruct_dwis
from utils.data import (
    apply_normalization,
    invert_normalization,
    normalize_spatial_dimensions_with_params,
)
from utils.eval_protocol import evaluate_image_canonical
from utils.gradients import decode_explore_dti_bmatrix
from utils.repro_seed import set_seed

NB0, G, B = 2, 8, 2500.0
TX, TY, TZ = 10, 12, 10
CROP = (TX, TY, 9)
PROLATE = np.diag([1.6e-3, 0.4e-3, 0.4e-3])
BACKGROUND = 5.0
ROOT = Path(__file__).resolve().parents[1]
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
REAL_BM = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"
EXPORT_SCRIPT = ROOT / "experiments" / "export_dbrain_qualitative_volumes.sh"


def _ns(**kwargs):
    return SimpleNamespace(**kwargs)


def _unit_dirs(n, seed=91021):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    v[0] = np.array([1.0, 0.0, 0.0])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _encode(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


def _with_b0(g, b=B, n_b0=NB0):
    return np.vstack([np.zeros((n_b0, 6)), _encode(np.full(len(g), b), g)])


def _phantom():
    """Tissue block with a Y proton-density ramp, so each Y plane has its own max."""
    g = _unit_dirs(G)
    bvals, bvecs = decode_explore_dti_bmatrix(_with_b0(g))
    g_full = np.vstack([np.zeros((NB0, 3)), g])
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_full, PROLATE, g_full))
    vol = np.full((TX, TY, TZ, len(bvals)), BACKGROUND)
    # Ramp only the tissue. A ramp on the background lifts it over the 0.02 ROI cut.
    pd = np.linspace(0.5, 1.0, TY)
    tissue = signal.reshape(1, 1, 1, -1) * pd[2:10].reshape(1, -1, 1, 1)
    vol[1:9, 2:10, 1:10, :] = tissue  # 8 x 8 x 9; the crop drops the last tissue slice
    gt01, params = normalize_spatial_dimensions_with_params(vol)
    return gt01, np.asarray(params, dtype=np.float64), bvals, bvecs


class Synth:
    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.gt01, self.params, self.bvals, self.bvecs = _phantom()
        self.checkpoint_root = tmp_path / "checkpoints"
        self.metrics_root = tmp_path / "metrics"
        self.images_root = tmp_path / "images"

    def config(self, **_overrides):
        data = _ns(
            num_b0s=NB0,
            num_volumes=G,
            noise_sigma=0.1,
            bvalue=2500,
            nii_path="unused.nii",
            bvecs_path="unused.txt",
            take_x=CROP[0],
            take_y=CROP[1],
            take_z=CROP[2],
        )
        train = _ns(
            num_epochs=1,
            device="cpu",
            mask_p=0.3,
            dropout_p=0.3,
            learning_rate=0.0001,
            batch_size=1,
            use_scheduler=False,
            checkpoint_dir=str(self.checkpoint_root),
            seed=91021,
            reproducible=True,
        )
        reconstruct = _ns(
            n_preds=1,
            mask_p=0.3,
            device="cpu",
            metrics_dir=str(self.metrics_root),
            images_dir=str(self.images_root),
            compute_dti=True,
            metrics_roi_threshold=0.02,
            mc_dropout=False,
        )
        model = _ns(in_channel=G, out_channel=G)
        return _ns(
            dbrain=_ns(data=data, train=train, reconstruct=reconstruct, model=model)
        )

    def loader(self):
        synth = self

        class _Loader:
            norm_params_ = synth.params
            affine_ = np.eye(4, dtype=np.float64)

            def load_data(self):
                return synth.gt01, synth.gt01.copy()

            def load_gradient_table(self):
                return _ns(bvals=synth.bvals, bvecs=synth.bvecs)

        return _Loader()

    def leaf(self):
        return (
            Path("bvalue_2500")
            / f"num_volumes_{G}"
            / "noise_sigma_0.1"
            / "learning_rate_0.0001"
        )

    def checkpoint_file(self):
        return self.checkpoint_root / self.leaf() / "best_loss_checkpoint.pth"

    def metrics_dir(self):
        return self.metrics_root / self.leaf()

    def touch_checkpoint(self):
        path = self.checkpoint_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ckpt")
        return path


@pytest.fixture
def synth(tmp_path):
    return Synth(tmp_path)


@pytest.fixture
def patched_run(monkeypatch):
    import mds2s.run as run_mod

    def _patch(case: Synth, *, touch_checkpoint=True):
        calls = {}
        monkeypatch.delenv("MDS2S_SAVE_VOLUME_DIR", raising=False)
        monkeypatch.setattr(run_mod, "setup_logging", lambda **_: "test.log")
        monkeypatch.setattr(run_mod, "load_config", lambda _p: case.config())
        monkeypatch.setattr(run_mod, "DBrainDataLoader", lambda **_: case.loader())
        monkeypatch.setattr(
            run_mod,
            "load_checkpoint",
            lambda model, optimizer, filename, device: (
                model,
                optimizer,
                0,
                None,
                None,
                0.0,
            ),
        )

        def _fake_reconstruct(**kw):
            calls["reconstruct"] = kw
            dwi = case.gt01[..., NB0:]
            return np.transpose(dwi, (2, 3, 0, 1)).astype(np.float64)

        monkeypatch.setattr(run_mod, "reconstruct_dwis", _fake_reconstruct)
        if touch_checkpoint:
            case.touch_checkpoint()
        return run_mod, calls

    return _patch


def _run(run_mod, **kwargs):
    defaults = dict(
        dataset="dbrain",
        train=False,
        generate_images=False,
        use_wandb=False,
        seed_override=91021,
    )
    defaults.update(kwargs)
    run_mod.main(**defaults)


def test_zvxy_to_xyzv_maps_axes_and_crops():
    rng = np.random.default_rng(0)
    z, v, x, y = TZ, G, TX, TY
    arr = rng.random((z, v, x, y))
    out = zvxy_to_xyzv(arr, n_volumes=v)
    assert out.shape == (x, y, z, v)
    picks = rng.integers(0, [x, y, z, v], size=(5, 4))
    for xi, yi, zi, vi in picks:
        assert out[xi, yi, zi, vi] == arr[zi, vi, xi, yi]
    np.testing.assert_array_equal(xyzv_to_zvxy(out), arr)
    cropped = zvxy_to_xyzv(arr, n_volumes=v, crop=CROP)
    assert cropped.shape == (TX, TY, CROP[2], G)


def test_zvxy_to_xyzv_rejects_xyzv_input():
    xyzv = np.zeros((TX, TY, TZ, G))
    with pytest.raises(ValueError, match="mds2s_expects_zvxy"):
        zvxy_to_xyzv(xyzv, n_volumes=G)


def test_zvxy_to_xyzv_rejects_crop_out_of_range():
    zvxy = np.zeros((TZ, G, TX, TY))
    with pytest.raises(ValueError, match="mds2s_crop_out_of_range"):
        zvxy_to_xyzv(zvxy, n_volumes=G, crop=(TX, TY, TZ + 1))


def test_resolve_reconstruct_checkpoint(tmp_path):
    default = tmp_path / "best_loss_checkpoint.pth"
    default.write_bytes(b"default")
    other = tmp_path / "other.pth"
    other.write_bytes(b"other")
    assert resolve_reconstruct_checkpoint(str(tmp_path), None) == str(default)
    assert resolve_reconstruct_checkpoint(str(tmp_path), str(other)) == str(other)
    with pytest.raises(FileNotFoundError, match="mds2s_checkpoint_missing"):
        resolve_reconstruct_checkpoint(str(tmp_path / "missing"), None)


def test_export_mds2s_arm_matches_row_tool_contract(synth, tmp_path):
    native = synth.gt01[:TX, :TY, : CROP[2], NB0:]
    gt = synth.gt01[:TX, :TY, : CROP[2]]
    out = tmp_path / "arm"
    paths = export_mds2s_arm(
        str(out),
        native,
        gt,
        synth.params,
        synth.bvals,
        synth.bvecs,
        nb0=NB0,
        affine=np.eye(4),
    )
    loaded = np.load(paths["native_npy"])
    np.testing.assert_allclose(loaded, native, atol=1e-6)
    vol = np.load(out / "denoised_mds2s.npy")
    assert vol.shape == (TX, TY, CROP[2], NB0 + G)
    b0 = invert_normalization(gt[..., :NB0], synth.params[:NB0])
    np.testing.assert_allclose(vol[..., :NB0], b0, rtol=1e-5, atol=1e-5)
    recovered = apply_normalization(vol, synth.params)[..., NB0:]
    np.testing.assert_allclose(
        recovered, np.asarray(native, dtype=np.float32), atol=1e-4
    )
    assert (out / "bvals").is_file()
    assert (out / "bvecs").is_file()
    assert not (out / "denoised_mds2s_raw.npy").exists()
    with pytest.raises(ValueError, match="mds2s_export_spatial_mismatch"):
        export_mds2s_arm(
            str(tmp_path / "bad"),
            native,
            np.zeros((TX, TY, CROP[2] - 1, NB0 + G)),
            synth.params,
            synth.bvals,
            synth.bvecs,
            nb0=NB0,
            affine=np.eye(4),
        )
    with pytest.raises(ValueError, match="mds2s_export_requires_norm_params"):
        export_mds2s_arm(
            str(tmp_path / "none"),
            native,
            gt,
            None,
            synth.bvals,
            synth.bvecs,
            nb0=NB0,
            affine=np.eye(4),
        )


def test_enable_mc_dropout_only_dropout_layers():
    model = Self2self(4, 4, 0.3).eval()
    assert enable_mc_dropout(model) == 10
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(dropouts) == 10 and all(layer.training for layer in dropouts)
    assert norms and all(not layer.training for layer in norms)


def test_reconstruct_dwis_mc_dropout_is_stochastic_default_is_not():
    torch.manual_seed(0)
    model = Self2self(4, 4, 0.5)
    data = torch.rand(2, 4, 8, 8)
    loader = DataLoader(TensorDataset(data), batch_size=1, shuffle=False)

    def _run(seed, mc):
        torch.manual_seed(seed)
        np.random.seed(seed)
        return reconstruct_dwis(
            model,
            loader,
            "cpu",
            tuple(data.shape),
            mask_p=0.0,
            n_preds=2,
            mc_dropout=mc,
        )

    first = _run(1, False)
    second = _run(2, False)
    np.testing.assert_array_equal(first, second)
    left = _run(1, True)
    right = _run(2, True)
    assert np.max(np.abs(left - right)) > 1e-6


def test_reconstruct_mc_dropout_without_dropout_raises():
    model = torch.nn.Conv2d(1, 1, 1)
    data = torch.zeros(1, 1, 4, 4)
    loader = DataLoader(TensorDataset(data), batch_size=1)
    with pytest.raises(ValueError, match="mc_dropout_no_dropout_layers"):
        reconstruct_dwis(
            model, loader, "cpu", tuple(data.shape), n_preds=1, mc_dropout=True
        )


def test_run_main_perfect_reconstruction_scores_inf_on_crop(synth, patched_run):
    run_mod, calls = patched_run(synth)
    _run(run_mod)
    mdir = synth.metrics_dir()
    roi = json.loads((mdir / "metrics_roi.json").read_text(encoding="utf-8"))
    image = json.loads((mdir / "image_metrics.json").read_text(encoding="utf-8"))
    dti = json.loads((mdir / "dti_metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((mdir / "run_manifest.json").read_text(encoding="utf-8"))
    assert roi["psnr"] == float("inf")
    assert image["image_protocol_version"] == 2
    assert image["roi_voxels"] == 512
    assert dti["dti_protocol_version"] == 2
    assert dti["dti_roi_voxels"] == 512
    assert dti["fa_mae"] == pytest.approx(0.0, abs=1e-6)
    assert manifest["config"]["eval_crop"] == [TX, TY, CROP[2]]
    assert manifest["config"]["eval_layout"] == "xyzv"
    assert manifest["metrics_policy"]["primary_postprocess"] == "clip"
    assert calls["reconstruct"]["mc_dropout"] is False


def test_run_main_exports_native_and_physical_arm(
    synth, patched_run, monkeypatch, tmp_path
):
    run_mod, _calls = patched_run(synth)
    out = tmp_path / "export"
    monkeypatch.setenv("MDS2S_SAVE_VOLUME_DIR", str(out))
    _run(run_mod)
    native = np.load(out / "denoised_mds2s_native_xyzv.npy")
    expected = synth.gt01[:TX, :TY, : CROP[2], NB0:]
    assert native.shape == expected.shape
    np.testing.assert_allclose(native, expected, atol=1e-6)
    vol = np.load(out / "denoised_mds2s.npy")
    assert vol.shape == (TX, TY, CROP[2], NB0 + G)
    assert (out / "bvals").is_file()
    assert (out / "bvecs").is_file()
    assert not (out / "denoised_mds2s_raw.npy").exists()


def test_run_main_refuses_missing_checkpoint(synth, patched_run):
    run_mod, calls = patched_run(synth, touch_checkpoint=False)
    with pytest.raises(FileNotFoundError, match="mds2s_checkpoint_missing"):
        _run(run_mod)
    assert "reconstruct" not in calls


def test_run_main_mc_dropout_separate_dir(synth, patched_run):
    run_mod, calls = patched_run(synth)
    _run(run_mod, mc_dropout_override=True)
    mdir = synth.metrics_dir() / MC_DROPOUT_SUBDIR
    manifest = json.loads((mdir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["mc_dropout"] is True
    assert calls["reconstruct"]["mc_dropout"] is True
    assert not (synth.metrics_dir() / "metrics.json").exists()


def test_run_main_figures_receive_cropped_zvxy(synth, patched_run, monkeypatch):
    run_mod, _calls = patched_run(synth)
    seen = []

    def _compare(**kwargs):
        seen.append(kwargs)

    def _single(source_volume, file_name="", volume_idx=0, slice_idx=None):
        seen.append(source_volume)

    def _no_wandb_image(*_args, **_kwargs):
        raise AssertionError("wandb.Image called without a run")

    monkeypatch.setattr(run_mod, "fully_compare_volumes", _compare)
    monkeypatch.setattr(run_mod, "visualize_single_volume", _single)
    if run_mod.wandb is not None:
        monkeypatch.setattr(run_mod.wandb, "Image", _no_wandb_image)
    _run(run_mod, generate_images=True)
    compares = [item for item in seen if isinstance(item, dict)]
    assert len(compares) == G
    expected = (CROP[2], G, TX, TY)
    for item in compares:
        for key in ("original_volume", "noisy_volume", "denoised_volume"):
            assert item[key].shape == expected
        denoised = item["denoised_volume"]
        assert float(denoised.min()) >= 0.0
        assert float(denoised.max()) <= 1.0


def test_no_src_reads_contaminated_mds2s_raw():
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "src").rglob("*.py")
        if "denoised_mds2s_raw" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_export_script_pins_mds2s_seed_and_checkpoint():
    text = EXPORT_SCRIPT.read_text(encoding="utf-8")
    start = text.index("python -m mds2s.run")
    block = text[start : text.index("\nfi", start)]
    assert "--seed 91021" in block
    assert "--checkpoint" in block


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to score the real D-Brain phantom",
)
@pytest.mark.skipif(
    not REAL_NII.exists(), reason="D-Brain data is gitignored; local only"
)
def test_real_mds2s_eval_path_matches_canonical_noisy_row():
    set_seed(91021)  # same order as mds2s.run: seed, then load_data
    from utils.data import DBrainDataLoader

    loader = DBrainDataLoader(
        nii_path=str(REAL_NII),
        bvecs_path=str(REAL_BM),
        bvalue=2500,
        noise_sigma=0.1,
        noise_type="rician",
        n_coils=1,
    )
    gt, noisy = loader.load_data()
    nb0, n_dwi = 6, 60
    take = nb0 + n_dwi
    gt_xyzv = zvxy_to_xyzv(
        np.transpose(gt[..., nb0:take], (2, 3, 0, 1)),
        n_volumes=n_dwi,
        crop=(128, 128, 96),
    )
    noisy_xyzv = zvxy_to_xyzv(
        np.transpose(noisy[..., nb0:take], (2, 3, 0, 1)),
        n_volumes=n_dwi,
        crop=(128, 128, 96),
    )
    identity = evaluate_image_canonical(
        gt_xyzv, gt_xyzv, roi_threshold=0.02, n_volumes=n_dwi
    )
    assert identity["roi_voxels"] == 506_452
    assert identity["variants"]["clip"]["roi"]["psnr"] == float("inf")
    scored = evaluate_image_canonical(
        noisy_xyzv, gt_xyzv, roi_threshold=0.02, n_volumes=n_dwi
    )
    clip = scored["variants"]["clip"]
    assert clip["full"]["psnr"] == pytest.approx(17.8294, abs=1e-3)
    assert clip["roi"]["psnr"] == pytest.approx(20.0061, abs=1e-3)
