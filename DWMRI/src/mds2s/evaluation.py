"""MD-S2S evaluation layout: (Z, V, X, Y) reconstruction to the shared (X, Y, Z, V) crop."""

import logging
import os
from typing import Optional, Tuple

import numpy as np

from paper_eval.export_denoised import assemble_denorm_4d, save_arm

Crop = Tuple[Optional[int], Optional[int], Optional[int]]
NATIVE_NPY = "denoised_mds2s_native_xyzv.npy"
MC_DROPOUT_SUBDIR = "inference_mc_dropout"


def zvxy_to_xyzv(
    arr_zvxy: np.ndarray, *, n_volumes: int, crop: Optional[Crop] = None
) -> np.ndarray:
    """``(Z, V, X, Y)`` to ``(X, Y, Z, V)``, then optional ``(take_x, take_y, take_z)``.

    The diffusion axis must already be axis 1. An ``(X, Y, Z, V)`` array fails here
    instead of being scored as if Y were the volume axis.
    """
    a = np.asarray(arr_zvxy)
    if a.ndim != 4 or a.shape[1] != int(n_volumes):
        raise ValueError(f"mds2s_expects_zvxy shape={a.shape} n_volumes={n_volumes}")
    # (2, 3, 0, 1) maps (Z, V, X, Y) -> (X, Y, Z, V) and is its own inverse.
    out = np.transpose(a, (2, 3, 0, 1))
    if crop is not None:
        for c, s in zip(crop, out.shape[:3]):
            if c is not None and not 0 < int(c) <= s:
                raise ValueError(
                    f"mds2s_crop_out_of_range crop={crop} spatial={out.shape[:3]}"
                )
        tx, ty, tz = crop
        out = out[:tx, :ty, :tz]
    return np.ascontiguousarray(out)


def xyzv_to_zvxy(arr_xyzv: np.ndarray) -> np.ndarray:
    """``(X, Y, Z, V)`` back to ``(Z, V, X, Y)`` for the slice-wise figure helpers."""
    return np.ascontiguousarray(np.transpose(np.asarray(arr_xyzv), (2, 3, 0, 1)))


def eval_crop(data_cfg) -> Crop:
    """Paper crop from ``data.take_x/y/z``. Missing keys mean no crop (Stanford)."""
    return tuple(getattr(data_cfg, k, None) for k in ("take_x", "take_y", "take_z"))


def resolve_reconstruct_checkpoint(checkpoint_dir: str, override: Optional[str]) -> str:
    """Checkpoint to load. A missing file is an error, not a random network."""
    path = override or os.path.join(checkpoint_dir, "best_loss_checkpoint.pth")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"mds2s_checkpoint_missing {path}: refusing to reconstruct with random weights"
        )
    return path


def export_mds2s_arm(
    out_dir: str,
    recon_native_xyzv: np.ndarray,
    gt_full01_xyzv: np.ndarray,
    norm_params,
    bvals,
    bvecs,
    *,
    nb0: int,
    affine,
) -> dict:
    """Write the normalized native DWIs and the physical ``[b0s, DWIs]`` arm.

    ``recon_native_xyzv`` is captured before clip or rescale. The native ``.npy`` is
    what ``dbrain_image_rows`` reads (``dwi01_npy``); ``denoised_mds2s.npy`` is what
    ``dbrain_dti_rows`` reads (``array``).
    """
    if norm_params is None:
        raise ValueError("mds2s_export_requires_norm_params")
    native = np.asarray(recon_native_xyzv)
    gt = np.asarray(gt_full01_xyzv)
    if native.shape[:3] != gt.shape[:3]:
        raise ValueError(
            f"mds2s_export_spatial_mismatch native={native.shape} gt={gt.shape}"
        )
    nb0 = int(nb0)
    take = nb0 + int(native.shape[-1])
    os.makedirs(out_dir, exist_ok=True)
    native_path = os.path.join(out_dir, NATIVE_NPY)
    np.save(native_path, native.astype(np.float32))
    vol_4d = assemble_denorm_4d(
        native,
        gt[..., :take],
        nb0,
        take,
        np.asarray(norm_params, dtype=np.float64)[:take],
    )
    paths = save_arm(
        out_dir,
        "mds2s",
        vol_4d,
        affine,
        np.asarray(bvals)[:take],
        np.asarray(bvecs)[:take],
        nb0,
    )
    logging.info(
        "Saved MD-S2S native %s and physical arm %s", native_path, paths["npy"]
    )
    return {**paths, "native_npy": native_path}
