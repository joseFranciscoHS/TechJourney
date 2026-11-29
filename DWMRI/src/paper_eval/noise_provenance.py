"""Empirical check that a denoised array came from the expected noise realization.

Run metadata is not enough: overriding ``train.seed`` silently changes the D-Brain
noise draw because the runners call ``set_seed(train_seed)`` right before
``load_data``. A denoiser's residual stays correlated with the noise of its own
input, so comparing that correlation against the expected seed and an alternate
seed identifies which realization was denoised.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from utils.eval_protocol import compute_roi_mask
from utils.noise import add_noise


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def check_noise_realization(
    arm_dwi01: np.ndarray,
    gt_fov01: np.ndarray,
    *,
    sigma: float,
    expected_seed: int,
    alt_seed: int,
    nb0: int,
    crop: Sequence[int],
    noise_type: str = "rician",
    roi_threshold: float = 0.02,
    margin: float = 0.02,
    z_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Compare residual-noise correlation for the expected seed vs an alternate seed.

    ``gt_fov01`` must be the normalized clean volume on the FULL field of view with
    all channels, because the RNG stream of ``add_noise`` depends on that shape.
    ``arm_dwi01`` is the arm's normalized DWI output on ``crop`` (``(X, Y, Z, G)``).
    ``z_range`` limits the correlation to a slab of the crop to bound memory.
    The global NumPy RNG state is restored on exit.
    """
    if expected_seed == alt_seed:
        raise ValueError("noise_check_requires_distinct_seeds")
    tx, ty, tz = (int(c) for c in crop)
    if np.asarray(arm_dwi01).shape != (tx, ty, tz, gt_fov01.shape[-1] - nb0):
        raise ValueError(
            f"noise_check_shape_mismatch arm={np.asarray(arm_dwi01).shape} "
            f"expected={(tx, ty, tz, gt_fov01.shape[-1] - nb0)}"
        )
    z0, z1 = z_range if z_range is not None else (0, tz)
    gt_dwi01 = np.asarray(gt_fov01[:tx, :ty, z0:z1, nb0:], dtype=np.float64)
    roi = compute_roi_mask(gt_dwi01, roi_threshold)
    if roi is None or not roi.any():
        raise ValueError("noise_check_empty_roi")
    resid = (np.asarray(arm_dwi01[:, :, z0:z1], dtype=np.float64) - gt_dwi01)[
        roi
    ].ravel()

    state = np.random.get_state()
    corrs: Dict[int, float] = {}
    try:
        for seed in (int(expected_seed), int(alt_seed)):
            # Same order as the runners: seed, then add_noise inside load_data.
            np.random.seed(seed)
            noisy = add_noise(gt_fov01, sigma, noise_type=noise_type)
            eps = (
                np.asarray(noisy[:tx, :ty, z0:z1, nb0:], dtype=np.float64) - gt_dwi01
            )[roi].ravel()
            corrs[seed] = _corr(resid, eps)
            del noisy, eps
    finally:
        np.random.set_state(state)

    corr_expected = corrs[int(expected_seed)]
    corr_alt = corrs[int(alt_seed)]
    return {
        "noise_seed_expected": int(expected_seed),
        "noise_seed_alt": int(alt_seed),
        "noise_corr_expected": corr_expected,
        "noise_corr_alt": corr_alt,
        "noise_realization_ok": bool(corr_expected > corr_alt + margin),
    }
