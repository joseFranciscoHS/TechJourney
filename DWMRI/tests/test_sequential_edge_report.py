"""Sequential edge volumes are scored apart from the interior window."""

import numpy as np
import pytest

from paper_eval.sequential_edge_report import (
    edge_subset_metrics,
    retrain_edge,
    sequential_edge_split,
)
from utils.eval_protocol import compute_roi_mask


def test_edge_split_k16_g60():
    edge, interior = sequential_edge_split(60, 16)
    assert edge.tolist() == list(range(15))
    assert interior.tolist() == list(range(15, 60))


def test_edge_split_rejects_bad_k():
    with pytest.raises(ValueError, match="edge_split_bad_k"):
        sequential_edge_split(60, 1)
    with pytest.raises(ValueError, match="edge_split_bad_k"):
        sequential_edge_split(60, 61)


def test_edge_report_detects_worse_edges():
    rng = np.random.default_rng(0)
    gt = np.zeros((4, 4, 4, 6), np.float32)
    gt[1:3, 1:3, 1:3, :] = 0.8
    native = gt.copy()
    native[..., :2] += rng.normal(0, 0.2, size=native[..., :2].shape).astype(np.float32)
    native[..., 2:] += rng.normal(0, 0.01, size=native[..., 2:].shape).astype(
        np.float32
    )
    scored = edge_subset_metrics(native, gt, k=3, roi_threshold=0.02)
    assert scored["interior"] - scored["edge"] > 3
    assert scored["roi_voxels"] == int(compute_roi_mask(gt, 0.02).sum())


def test_retrain_edge_rules():
    worse_edge = {"full": 20.0, "edge": 18.0, "interior": 21.0}
    above = {"full": 22.0, "interior": 22.0}
    assert retrain_edge(worse_edge, above) is True

    sign_flip = {"full": 21.0, "edge": 20.5, "interior": 21.2}
    flipped = {"full": 20.0, "interior": 22.0}
    assert retrain_edge(sign_flip, flipped) is True

    stable = {"full": 22.0, "edge": 21.5, "interior": 22.2}
    still_above = {"full": 23.0, "interior": 23.1}
    assert retrain_edge(stable, still_above) is False
