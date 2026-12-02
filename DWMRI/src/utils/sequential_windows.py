"""Clamped sliding windows for sequential-K inference.

Training draws a window start from ``0 .. G-K`` and supervises slot
``target_channel``. Inference builds one order per shell index so every volume
is denoised: interior targets keep that training window, and edge targets use
the nearest window that still contains them.
"""

from __future__ import annotations

import numpy as np

SEQUENTIAL_WINDOW_POLICY = "sliding_target_clamped_edges"


def _validate(
    num_vols: int, num_input: int, target_channel: int
) -> tuple[int, int, int]:
    g, k, tc = int(num_vols), int(num_input), int(target_channel)
    if not 1 <= k <= g:
        raise ValueError(f"sequential_window_k_out_of_range K={k} G={g}")
    if not 0 <= tc < k:
        raise ValueError(f"sequential_window_target_channel tc={tc} K={k}")
    return g, k, tc


# TODO: tech debt — edge targets were never supervised by sequential training; their quality under the clamped window is unmeasured.
def sequential_target_orders(
    num_vols: int, num_input: int, target_channel: int
) -> list[np.ndarray]:
    """One gradient order per target ``t=0..G-1`` with ``order[target_channel] == t``."""
    g, k, tc = _validate(num_vols, num_input, target_channel)
    orders: list[np.ndarray] = []
    for t in range(g):
        start = min(max(t - tc, 0), g - k)
        window = np.arange(start, start + k, dtype=np.int64)
        ctx = window[window != t]
        orders.append(np.concatenate([ctx[:tc], [t], ctx[tc:]]).astype(np.int64))
    return orders


def sequential_edge_targets(
    num_vols: int, num_input: int, target_channel: int
) -> np.ndarray:
    """Shell indices training never uses as targets under this window convention."""
    g, k, tc = _validate(num_vols, num_input, target_channel)
    targets = np.arange(g, dtype=np.int64)
    return targets[(targets < tc) | (targets > g - k + tc)]


def sampling_window_policy(sampling_mode: str, objective_mode: str = "hybrid") -> str:
    """Label stored on each run so collectors can drop pre-fix sequential rows."""
    if sampling_mode == "sequential":
        return SEQUENTIAL_WINDOW_POLICY
    if str(objective_mode).lower() != "hybrid":
        return f"{objective_mode}_target_policy"
    return "sliding_last_target"


def is_stale_sequential(sampling_mode: str | None, window_policy: str | None) -> bool:
    """True when a sequential run predates the clamped-edge inference convention."""
    return sampling_mode == "sequential" and window_policy != SEQUENTIAL_WINDOW_POLICY
