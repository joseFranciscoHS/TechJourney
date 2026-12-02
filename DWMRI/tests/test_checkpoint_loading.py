"""Strict checkpoint loading: a missing or incompatible file is not a random network."""

from pathlib import Path

import pytest
import torch
from torch import nn

from drcnet_hybrid_rgs.model import DenoiserNet
from restormer_hybrid_rgs.model import Restormer3D
from utils.checkpoint import load_checkpoint, load_model_for_inference
from utils.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


class _Net(nn.Module):
    def __init__(self, n_in=2, n_out=2):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)


def _save(path, model, epoch=7, best_loss=0.25):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "loss": 0.5,
            "best_loss": best_loss,
        },
        path,
    )


def test_inference_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint_missing"):
        load_model_for_inference(_Net(), str(tmp_path / "missing.pth"), "cpu")


def test_inference_load_rejects_missing_keys(tmp_path):
    path = tmp_path / "ckpt.pth"
    _save(path, _Net())
    with pytest.raises(RuntimeError):
        load_model_for_inference(_Net(n_out=3), str(path), "cpu")


def test_inference_load_rejects_shape_mismatch(tmp_path):
    path = tmp_path / "ckpt.pth"
    _save(path, _Net(n_in=2))
    with pytest.raises(RuntimeError):
        load_model_for_inference(_Net(n_in=4), str(path), "cpu")


def test_inference_load_roundtrip_returns_meta(tmp_path):
    src = _Net()
    path = tmp_path / "ckpt.pth"
    _save(path, src, epoch=7, best_loss=0.25)
    dst = _Net()
    meta = load_model_for_inference(dst, str(path), "cpu")
    for left, right in zip(src.parameters(), dst.parameters()):
        assert torch.equal(left, right)
    assert meta["epoch"] == 7
    assert meta["best_loss"] == pytest.approx(0.25)
    assert len(meta["sha256"]) == 64
    assert meta["path"] == str(path.resolve())


def test_inference_load_strips_dataparallel_prefix(tmp_path):
    src = _Net()
    path = tmp_path / "ckpt.pth"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": {f"module.{k}": v for k, v in src.state_dict().items()},
            "optimizer_state_dict": {},
            "loss": 0.1,
            "best_loss": 0.1,
        },
        path,
    )
    dst = _Net()
    load_model_for_inference(dst, str(path), "cpu")
    for left, right in zip(src.parameters(), dst.parameters()):
        assert torch.equal(left, right)


def test_resume_missing_file_starts_from_scratch(tmp_path):
    model, optimizer, epoch, scheduler, scaler, best = load_checkpoint(
        _Net(), None, str(tmp_path / "missing.pth"), device="cpu"
    )
    assert epoch == 0
    assert scheduler is None
    assert scaler is None
    assert best == float("inf")
    assert model is not None
    assert optimizer is None


def test_resume_incompatible_checkpoint_raises(tmp_path):
    path = tmp_path / "ckpt.pth"
    _save(path, _Net())
    with pytest.raises(RuntimeError):
        load_checkpoint(_Net(n_out=3), None, str(path), device="cpu")


def test_resume_corrupt_file_raises(tmp_path):
    path = tmp_path / "ckpt.pth"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        load_checkpoint(_Net(), None, str(path), device="cpu")


def _drcnet(shape):
    cfg = load_config(str(ROOT / "src" / "drcnet_hybrid_rgs" / "config.yaml")).dbrain
    model = cfg.model
    return DenoiserNet(
        input_channels=model.in_channel,
        output_channels=model.out_channel,
        groups=model.groups,
        dense_convs=model.dense_convs,
        residual=model.residual,
        base_filters=model.base_filters,
        output_shape=shape,
        device="cpu",
        output_activation=model.output_activation,
        use_film_conditioning=False,
    )


def test_drcnet_full_volume_model_loads_patch_checkpoint_strict(tmp_path):
    small = _drcnet((1, 16, 16, 16))
    path = tmp_path / "ckpt.pth"
    _save(path, small, epoch=3, best_loss=1.0)
    full = _drcnet((1, 128, 128, 96))
    load_model_for_inference(full, str(path), "cpu")
    for left, right in zip(small.parameters(), full.parameters()):
        assert torch.equal(left, right)


def test_restormer_full_model_loads_its_checkpoint_strict(tmp_path):
    cfg = load_config(str(ROOT / "src" / "restormer_hybrid_rgs" / "config.yaml")).dbrain
    model = cfg.model

    def make():
        return Restormer3D(
            inp_channels=model.in_channel,
            out_channels=model.out_channel,
            dim=model.dim,
            num_blocks=list(model.num_blocks),
            num_refinement_blocks=model.num_refinement_blocks,
            heads=list(model.heads),
            ffn_expansion_factor=model.ffn_expansion_factor,
            bias=model.bias,
            LayerNorm_type=model.LayerNorm_type,
            output_activation=model.output_activation,
            scale_and_shift=model.scale_and_shift,
            use_film_conditioning=False,
        )

    src = make()
    path = tmp_path / "ckpt.pth"
    _save(path, src, epoch=2, best_loss=0.5)
    load_model_for_inference(make(), str(path), "cpu")


def test_runners_have_no_lenient_loading():
    runners = list((ROOT / "src" / "drcnet_hybrid_rgs").glob("run*.py"))
    runners += list((ROOT / "src" / "restormer_hybrid_rgs").glob("run*.py"))
    runners.append(ROOT / "src" / "mds2s" / "run.py")
    fits = [
        ROOT / "src" / "drcnet_hybrid_rgs" / "fit.py",
        ROOT / "src" / "restormer_hybrid_rgs" / "fit.py",
        ROOT / "src" / "mds2s" / "fit.py",
    ]
    for path in runners:
        text = path.read_text()
        assert "strict=False" not in text, path
        assert "load_checkpoint(" not in text, path
    for path in fits:
        assert "strict=False" not in path.read_text(), path
