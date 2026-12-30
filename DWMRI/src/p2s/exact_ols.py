"""Patch2Self (2020) with exact leave-one-gradient-out OLS.

Each DWI direction is predicted from the other G-1 directions by ordinary
least squares with an intercept. Deterministic; no sketching and no DIPY.
"""

from __future__ import annotations

import numpy as np

# TODO: tech debt — max_cond checked on D-Brain only (30 to 1001); confirm on Stanford G=150
DEFAULT_MAX_COND = 1e8


def patch2self_exact(dwi, *, max_cond=DEFAULT_MAX_COND):
    """Patch2Self (2020) with exact OLS: predict each direction from the other G-1.

    ``dwi`` is (X, Y, Z, G) without b0s. Deterministic; no sketching.
    """
    n_dirs = dwi.shape[-1]
    x = dwi.reshape(-1, n_dirs).astype(np.float64)
    if n_dirs < 3 or x.shape[0] <= n_dirs or not np.isfinite(x).all():
        raise ValueError(f"p2s_bad_input {dwi.shape}")
    mean = x.mean(axis=0)
    centered = x - mean
    gram = centered.T @ centered
    out = np.empty_like(x)
    for g in range(n_dirs):
        keep = np.arange(n_dirs) != g
        block = gram[np.ix_(keep, keep)]
        if np.linalg.cond(block) > max_cond:
            raise ValueError(f"p2s_ill_conditioned direction={g}")
        weights = np.linalg.solve(block, gram[keep, g])
        out[:, g] = centered[:, keep] @ weights + mean[g]
    return out.reshape(dwi.shape)
