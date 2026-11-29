"""Gradient-table decoding for ExploreDTI-style b-matrices (D-Brain phantom)."""

import numpy as np


def bmatrix_rows_to_tensors(b_matrix: np.ndarray) -> np.ndarray:
    """Map (N, 6) rows [bxx, 2bxy, 2bxz, byy, 2byz, bzz] to (N, 3, 3) symmetric B."""
    m = np.asarray(b_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != 6:
        raise ValueError(f"expected (N, 6) b-matrix, got {m.shape}")
    bxx, bxy2, bxz2, byy, byz2, bzz = m.T
    tensors = np.empty((m.shape[0], 3, 3), dtype=np.float64)
    tensors[:, 0, 0], tensors[:, 1, 1], tensors[:, 2, 2] = bxx, byy, bzz
    tensors[:, 0, 1] = tensors[:, 1, 0] = bxy2 / 2.0
    tensors[:, 0, 2] = tensors[:, 2, 0] = bxz2 / 2.0
    tensors[:, 1, 2] = tensors[:, 2, 1] = byz2 / 2.0
    return tensors


def canonicalize_sign(bvecs: np.ndarray) -> np.ndarray:
    """Flip each vector so its largest-magnitude component is positive (g and -g are equivalent)."""
    v = np.asarray(bvecs, dtype=np.float64).copy()
    idx = np.argmax(np.abs(v), axis=1)
    signs = np.sign(v[np.arange(v.shape[0]), idx])
    signs[signs == 0] = 1.0
    return v * signs[:, None]


def direction_design_condition(bvecs: np.ndarray) -> float:
    """Condition number of the unscaled 6-column tensor design built from unit directions."""
    gx, gy, gz = np.asarray(bvecs, dtype=np.float64).T
    design = np.stack(
        [gx * gx, gy * gy, gz * gz, 2 * gx * gy, 2 * gx * gz, 2 * gy * gz], axis=1
    )
    return float(np.linalg.cond(design))


def decode_explore_dti_bmatrix(
    b_matrix: np.ndarray, *, b0_threshold: float = 50.0, rank1_rtol: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """Return (bvals, unit bvecs) with b = trace(B) and g = principal eigenvector of B.

    Raises ValueError when a diffusion row is not rank-1, which signals a wrong column convention.
    """
    tensors = bmatrix_rows_to_tensors(b_matrix)
    bvals = np.trace(tensors, axis1=1, axis2=2)
    bvecs = np.zeros((tensors.shape[0], 3), dtype=np.float64)
    dwi = bvals > b0_threshold
    if np.any(dwi):
        eigvals, eigvecs = np.linalg.eigh(
            tensors[dwi]
        )  # ascending; eigvecs[n, :, k] is the k-th
        principal = eigvecs[:, :, -1]
        rank1 = eigvals[:, -1, None, None] * np.einsum(
            "ni,nj->nij", principal, principal
        )
        resid = np.linalg.norm(tensors[dwi] - rank1, axis=(1, 2)) / bvals[dwi]
        if resid.max() > rank1_rtol:
            raise ValueError(
                f"b-matrix rows are not rank-1 (max relative residual {resid.max():.2e} > "
                f"{rank1_rtol:.0e}); expected ExploreDTI [bxx, 2bxy, 2bxz, byy, 2byz, bzz]"
            )
        bvecs[dwi] = canonicalize_sign(principal)
    bvals[~dwi] = 0.0
    return bvals, bvecs
