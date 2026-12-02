"""Sequential-K inference covers every shell volume (Tier 0b)."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from drcnet_hybrid_rgs.reconstruction import (
    reconstruct_dwis_sequential_sliding_k as reconstruct_drcnet,
)
from drcnet_hybrid_rgs.reconstruction2d import (
    reconstruct_dwis_sequential_sliding_k_2d as reconstruct_2d,
)
from restormer_hybrid_rgs.reconstruction import (
    reconstruct_dwis as reconstruct_restormer_window,
)
from restormer_hybrid_rgs.reconstruction import (
    reconstruct_dwis_sequential_sliding_k as reconstruct_restormer,
)
from utils.sequential_windows import (
    SEQUENTIAL_WINDOW_POLICY,
    is_stale_sequential,
    sampling_window_policy,
    sequential_edge_targets,
    sequential_target_orders,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = (np.random.default_rng(0).random((8, 4, 4, 5)) + 1).astype(np.float32)


class _TwiceTarget(nn.Module):
    """Returns 2x the last input channel and records that channel's bvec."""

    def __init__(self):
        super().__init__()
        self.examples = 0
        self.orient_rows = []

    def forward(self, inputs, orientation_info=None):
        self.examples += int(inputs.shape[0])
        if orientation_info is not None and orientation_info.numel() > 0:
            self.orient_rows.append(orientation_info[0, -1, :3].clone())
        return 2.0 * inputs[:, -1:]


def test_orders_match_training_windows_for_interior_targets():
    orders = sequential_target_orders(60, 16, 15)
    for target in range(15, 60):
        np.testing.assert_array_equal(
            orders[target], np.arange(target - 15, target + 1)
        )


def test_edge_targets_use_clamped_first_window():
    orders = sequential_target_orders(60, 16, 15)
    np.testing.assert_array_equal(orders[0], np.r_[np.arange(1, 16), 0])
    np.testing.assert_array_equal(orders[14], np.r_[np.arange(14), 15, 14])
    np.testing.assert_array_equal(sequential_edge_targets(60, 16, 15), np.arange(15))


@pytest.mark.parametrize(
    ("num_vols", "num_input", "target_channel"),
    [(8, 3, 2), (6, 3, 0), (6, 3, 1), (5, 5, 4), (1, 1, 0)],
)
def test_orders_cover_every_target_once(num_vols, num_input, target_channel):
    orders = sequential_target_orders(num_vols, num_input, target_channel)
    assert len(orders) == num_vols
    for target, order in enumerate(orders):
        assert order.shape == (num_input,)
        assert int(order[target_channel]) == target
        assert len(set(order.tolist())) == num_input
        assert int(order.min()) >= 0
        assert int(order.max()) < num_vols


def test_general_target_channel_edges():
    orders = sequential_target_orders(6, 3, 0)
    np.testing.assert_array_equal(orders[4], np.array([4, 3, 5]))
    np.testing.assert_array_equal(sequential_edge_targets(6, 3, 0), np.array([4, 5]))


@pytest.mark.parametrize(
    ("num_vols", "num_input", "target_channel"),
    [(5, 6, 0), (5, 3, 3), (5, 0, 0)],
)
def test_rejects_invalid_window_args(num_vols, num_input, target_channel):
    with pytest.raises(ValueError, match="sequential_window_"):
        sequential_target_orders(num_vols, num_input, target_channel)
    with pytest.raises(ValueError, match="sequential_window_"):
        sequential_edge_targets(num_vols, num_input, target_channel)


def test_window_policy_labels():
    assert sampling_window_policy("sequential") == SEQUENTIAL_WINDOW_POLICY
    assert sampling_window_policy("sequential", "hybrid") == SEQUENTIAL_WINDOW_POLICY
    assert sampling_window_policy("rgs") == "sliding_last_target"
    assert sampling_window_policy("rgs", "hybrid") == "sliding_last_target"
    assert sampling_window_policy("rgs", "angular") == "angular_target_policy"
    assert is_stale_sequential("sequential", None) is True
    assert is_stale_sequential("sequential", "sliding_last_target") is True
    assert is_stale_sequential("sequential", SEQUENTIAL_WINDOW_POLICY) is False
    assert is_stale_sequential("rgs", None) is False
    assert is_stale_sequential("rgs", "sliding_last_target") is False


def test_drcnet_sequential_denoises_every_volume():
    model = _TwiceTarget()
    out = reconstruct_drcnet(
        model,
        DATA,
        "cpu",
        mask_p=0.0,
        n_preds=2,
        num_input=3,
        target_channel=2,
        pred_chunk_size=1,
    )
    np.testing.assert_allclose(out, 2 * DATA, rtol=1e-6)
    assert model.examples == DATA.shape[0] * 2


def test_drcnet_sequential_orientation_rows_follow_order():
    bvecs = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    bvals = np.full(8, 2500.0, dtype=np.float32)
    model = _TwiceTarget()
    reconstruct_drcnet(
        model,
        DATA,
        "cpu",
        mask_p=0.0,
        n_preds=2,
        num_input=3,
        target_channel=2,
        pred_chunk_size=1,
        seed=0,
        bvecs=bvecs,
        bvals=bvals,
    )
    assert len(model.orient_rows) == 16
    for target in range(8):
        expected = torch.from_numpy(bvecs[target])
        for copy in range(2):
            torch.testing.assert_close(model.orient_rows[2 * target + copy], expected)


def test_drcnet_sequential_seeded_is_reproducible():
    kwargs = dict(
        data=DATA,
        device="cpu",
        mask_p=0.3,
        n_preds=2,
        num_input=3,
        target_channel=2,
        pred_chunk_size=1,
        seed=7,
    )
    first = reconstruct_drcnet(_TwiceTarget(), **kwargs)
    second = reconstruct_drcnet(_TwiceTarget(), **kwargs)
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, 2 * DATA)


def test_restormer_sequential_denoises_every_volume():
    model = _TwiceTarget()
    out = reconstruct_restormer(
        model,
        DATA,
        "cpu",
        mask_p=0.0,
        n_preds=2,
        num_input=3,
        target_channel=2,
        patch_size=4,
        overlap=0,
        use_amp=False,
    )
    np.testing.assert_allclose(out, 2 * DATA, rtol=1e-5)
    assert model.examples == DATA.shape[0] * 2 * 2


def test_reconstruct_dwis_target_slots_nan_elsewhere():
    volume = torch.from_numpy(DATA[:3, :, :, :4].copy())
    model = _TwiceTarget()
    kwargs = dict(
        model=model,
        data=volume,
        device="cpu",
        mask_p=0.0,
        n_preds=2,
        patch_size=4,
        overlap=0,
        use_amp=False,
    )
    reconstructed = reconstruct_restormer_window(**kwargs, target_slots=(2,))
    np.testing.assert_allclose(reconstructed[2], 2 * volume[2].numpy(), rtol=1e-5)
    assert np.isnan(reconstructed[0]).all()
    assert np.isnan(reconstructed[1]).all()
    with pytest.raises(ValueError, match="target_slots"):
        reconstruct_restormer_window(**kwargs, target_slots=(3,))


@pytest.mark.parametrize("slice_chunk_size", [None, 2])
def test_2d_sequential_denoises_every_volume_unscaled(slice_chunk_size):
    model = _TwiceTarget()
    out = reconstruct_2d(
        model,
        DATA,
        "cpu",
        mask_p=0.0,
        n_preds=2,
        num_input=3,
        target_channel=2,
        slice_chunk_size=slice_chunk_size,
    )
    np.testing.assert_allclose(out, 2 * DATA, rtol=1e-6)
    assert model.examples == DATA.shape[0] * 2 * DATA.shape[-1]


@pytest.mark.parametrize("impl", ["drcnet3d", "restormer3d", "2d"])
def test_sequential_raises_on_incomplete_coverage(monkeypatch, impl):
    if impl == "drcnet3d":
        import drcnet_hybrid_rgs.reconstruction as mod

        def call():
            return mod.reconstruct_dwis_sequential_sliding_k(
                _TwiceTarget(),
                DATA,
                "cpu",
                mask_p=0.0,
                n_preds=2,
                num_input=3,
                target_channel=2,
                pred_chunk_size=1,
            )

    elif impl == "restormer3d":
        import restormer_hybrid_rgs.reconstruction as mod

        def call():
            return mod.reconstruct_dwis_sequential_sliding_k(
                _TwiceTarget(),
                DATA,
                "cpu",
                mask_p=0.0,
                n_preds=2,
                num_input=3,
                target_channel=2,
                patch_size=4,
                overlap=0,
                use_amp=False,
            )

    else:
        import drcnet_hybrid_rgs.reconstruction2d as mod

        def call():
            return mod.reconstruct_dwis_sequential_sliding_k_2d(
                _TwiceTarget(),
                DATA,
                "cpu",
                mask_p=0.0,
                n_preds=2,
                num_input=3,
                target_channel=2,
            )

    real = mod.sequential_target_orders

    def drop_last(*args, **kwargs):
        return real(*args, **kwargs)[:-1]

    monkeypatch.setattr(mod, "sequential_target_orders", drop_last)
    with pytest.raises(RuntimeError, match="sequential_coverage_incomplete"):
        call()


def test_sequential_reconstructors_use_shared_orders():
    functions = (
        reconstruct_drcnet,
        reconstruct_restormer,
        reconstruct_2d,
    )
    for fn in functions:
        source = inspect.getsource(fn)
        assert "sequential_target_orders(" in source
        assert "- num_input + 1" not in source
        assert "Preserve edge" not in source


def test_run_sites_stamp_window_policy():
    relatives = (
        "src/drcnet_hybrid_rgs/run.py",
        "src/restormer_hybrid_rgs/run.py",
        "src/drcnet_hybrid_rgs/run2d_hybrid.py",
        "src/restormer_hybrid_rgs/run2d_hybrid.py",
    )
    for relative in relatives:
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "sampling_window_policy(" in text
        assert '"window_policy": "sliding_last_target"' not in text
