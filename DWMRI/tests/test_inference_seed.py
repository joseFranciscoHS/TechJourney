"""Inference masks and context draws follow one explicit seed."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from munch import munchify
from torch import nn

from drcnet_hybrid_rgs.reconstruction import reconstruct_dwis_rgs as drcnet_rgs
from restormer_hybrid_rgs.reconstruction import reconstruct_dwis_rgs as restormer_rgs
from restormer_hybrid_rgs.reconstruction import (
    reconstruct_dwis_sequential_sliding_k as restormer_sequential,
)
from utils.repro_seed import resolve_inference_seed

ROOT = Path(__file__).resolve().parents[1]
CALLS = {
    "reconstruct_dwis_rgs",
    "reconstruct_dwis_sequential_sliding_k",
    "reconstruct_dwis_rgs_2d",
    "reconstruct_dwis_sequential_sliding_k_2d",
}


class _LastChannel(nn.Module):
    def forward(self, inputs, orientation_info=None):
        del orientation_info
        return inputs[:, -1:]


def test_inference_seed_defaults_to_train_seed():
    settings = munchify({"train": {"seed": 91021}, "reconstruct": {"seed": None}})
    assert resolve_inference_seed(settings) == 91021
    settings.reconstruct.seed = 91031
    assert resolve_inference_seed(settings) == 91031


def _sequential(seed):
    data = np.ones((4, 4, 4, 4), dtype=np.float32)
    return restormer_sequential(
        _LastChannel(),
        data,
        "cpu",
        mask_p=0.5,
        n_preds=2,
        num_input=3,
        target_channel=2,
        patch_size=4,
        overlap=0,
        use_amp=False,
        pred_chunk_size=1,
        seed=seed,
    )


def test_restormer_sequential_seeded_is_reproducible():
    first = _sequential(91021)
    second = _sequential(91021)
    other = _sequential(1)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_restormer_sequential_masks_differ_across_windows():
    data = np.ones((4, 4, 4, 4), dtype=np.float32)
    out = restormer_sequential(
        _LastChannel(),
        data,
        "cpu",
        mask_p=0.5,
        n_preds=1,
        num_input=3,
        target_channel=2,
        patch_size=4,
        overlap=0,
        use_amp=False,
        pred_chunk_size=1,
        seed=7,
    )
    # One draw per window on an all-ones volume, so the output is the mask.
    assert not np.array_equal(out[0], out[1])


def _rgs_pair(fn, **kwargs):
    data = np.ones((4, 2, 2, 2), dtype=np.float32)
    common = dict(
        mask_p=0.5,
        n_preds=2,
        n_context=2,
        target_channel=1,
        num_input=2,
        pred_chunk_size=1,
    )
    common.update(kwargs)
    model = _LastChannel()
    return (
        fn(model, data, "cpu", seed=5, **common),
        fn(_LastChannel(), data, "cpu", seed=5, **common),
        fn(_LastChannel(), data, "cpu", seed=6, **common),
    )


def test_drcnet_rgs_seeded_is_reproducible():
    same_a, same_b, other = _rgs_pair(drcnet_rgs)
    assert np.array_equal(same_a, same_b)
    assert not np.array_equal(same_a, other)


def test_restormer_rgs_seeded_is_reproducible():
    same_a, same_b, other = _rgs_pair(
        restormer_rgs, patch_size=2, overlap=0, use_amp=False
    )
    assert np.array_equal(same_a, same_b)
    assert not np.array_equal(same_a, other)


def _called_name(node):
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def test_runner_reconstruct_calls_pass_inference_seed():
    files = list((ROOT / "src" / "drcnet_hybrid_rgs").glob("run*.py"))
    files += list((ROOT / "src" / "restormer_hybrid_rgs").glob("run*.py"))
    seen = 0
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or _called_name(node) not in CALLS:
                continue
            seeds = [kw for kw in node.keywords if kw.arg == "seed"]
            assert len(seeds) == 1, f"{path} call is missing seed"
            value = seeds[0].value
            assert isinstance(value, ast.Call)
            fname = (
                value.func.attr
                if isinstance(value.func, ast.Attribute)
                else value.func.id
            )
            assert fname == "resolve_inference_seed", path
            seen += 1
    assert seen >= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA preflight on Lightning")
def test_cuda_seeded_rgs_reproducible():
    data = np.ones((4, 2, 2, 2), dtype=np.float32)
    kwargs = dict(
        mask_p=0.5,
        n_preds=2,
        n_context=1,
        target_channel=1,
        num_input=2,
        pred_chunk_size=1,
        seed=91021,
    )
    first = drcnet_rgs(_LastChannel(), data, "cuda", **kwargs)
    second = drcnet_rgs(_LastChannel(), data, "cuda", **kwargs)
    assert np.array_equal(first, second)
