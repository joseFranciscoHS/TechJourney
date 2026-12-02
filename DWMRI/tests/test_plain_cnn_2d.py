"""Plain-CNN-2D trains through the shared fit_model call."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from drcnet_hybrid_rgs.data2d import TrainingDataSet2D
from drcnet_hybrid_rgs.fit import fit_model as fit_drcnet
from drcnet_hybrid_rgs.model2d import DenoiserNet2D
from restormer_hybrid_rgs.fit import fit_model as fit_restormer
from restormer_hybrid_rgs.model2d import ResCNN2D
from restormer_hybrid_rgs.restormer_arch_2d import Restormer2D
from utils.checkpoint import load_model_for_inference


def test_plain_cnn_2d_accepts_orientation_info():
    model = DenoiserNet2D(input_channels=3)
    out = model(torch.zeros(2, 3, 8, 8), orientation_info=None)
    assert out.shape == (2, 1, 8, 8)


def _loader():
    data = np.random.default_rng(0).random((16, 16, 2, 6)).astype(np.float32)
    dataset = TrainingDataSet2D(
        data,
        shell_sampling_mode="rgs",
        num_input_volumes=3,
        target_channel=2,
        mask_p=0.5,
        patch_hw=(8, 8),
        step=8,
        sample_rng_seed=0,
    )
    return DataLoader(dataset, batch_size=4, shuffle=False)


def _fit(fit, model, tmp_path):
    fit(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        scheduler=None,
        train_loader=_loader(),
        num_epochs=1,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        loss_dir=None,
        use_amp=False,
        supervised_mode=False,
    )
    saved = tmp_path / "best_loss_checkpoint.pth"
    assert saved.is_file()
    return saved


def test_fit_model_smoke_plain_cnn(tmp_path):
    saved = _fit(fit_drcnet, DenoiserNet2D(input_channels=3), tmp_path)
    fresh = DenoiserNet2D(input_channels=3)
    load_model_for_inference(fresh, str(saved), "cpu")


def test_fit_model_smoke_res_cnn(tmp_path):
    saved = _fit(fit_restormer, ResCNN2D(inp_channels=3, dim=8, num_blocks=1), tmp_path)
    fresh = ResCNN2D(inp_channels=3, dim=8, num_blocks=1)
    load_model_for_inference(fresh, str(saved), "cpu")


def test_fit_model_smoke_restormer_2d(tmp_path):
    model = Restormer2D(
        inp_channels=3,
        dim=8,
        num_blocks=[1, 1, 1],
        heads=[1, 1, 1],
        num_refinement_blocks=1,
    )
    saved = _fit(fit_restormer, model, tmp_path)
    fresh = Restormer2D(
        inp_channels=3,
        dim=8,
        num_blocks=[1, 1, 1],
        heads=[1, 1, 1],
        num_refinement_blocks=1,
    )
    load_model_for_inference(fresh, str(saved), "cpu")
