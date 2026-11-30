import argparse
import logging
import os

import numpy as np
from dipy.denoise.localpca import mppca

from paper_eval.dti_metrics import (
    bvals_bvecs_truncated_from_dbrain_matrix,
    evaluate_dti_canonical,
    save_dti_metrics,
)
from utils.eval_protocol import (
    apply_primary_postprocess,
    canonical_metrics_policy,
    evaluate_image_canonical,
    primary_metrics,
    save_image_metrics,
    save_run_manifest,
)

logging.basicConfig(level=logging.INFO)


def run_mppca(
    noisy_xyzv: np.ndarray,
    gt_xyzv: np.ndarray,
    out_dir: str,
    patch_radius: int = 2,
    *,
    bvecs_path: str | None = None,
    bvalue: float = 2500.0,
    metrics_roi_threshold: float | None = 0.02,
    rescale_to_01: bool = True,
    rescale_mode: str = "per_volume",
    clip_to_range: bool = True,
    norm_params: np.ndarray | None = None,
    gt_full_xyzv: np.ndarray | None = None,
):
    nv = int(noisy_xyzv.shape[-1])
    nb0 = None
    if gt_full_xyzv is not None:
        # Reject a shifted or DWI-only stack before the MP-PCA fit.
        if gt_full_xyzv.ndim != 4 or gt_full_xyzv.shape[:3] != noisy_xyzv.shape[:3]:
            raise ValueError(
                "gt_full must be [b0s, the same DWIs as --gt]; "
                f"got shape {tuple(gt_full_xyzv.shape)}, noisy {tuple(noisy_xyzv.shape)}"
            )
        nb0 = int(gt_full_xyzv.shape[-1]) - nv
        dwi_aligned = nb0 >= 1 and np.allclose(gt_full_xyzv[..., nb0:], gt_xyzv)
        if not dwi_aligned:
            raise ValueError(
                "gt_full must be [b0s, the same DWIs as --gt]; "
                f"got V={gt_full_xyzv.shape[-1]}, nv={nv}"
            )
        if bvecs_path is not None:
            bvals_chk, _ = bvals_bvecs_truncated_from_dbrain_matrix(
                bvecs_path, bvalue=bvalue, n_volumes=nb0 + nv
            )
            n_b0_table = int(np.sum(np.asarray(bvals_chk) <= 50.0))
            if n_b0_table != nb0:
                raise ValueError(
                    "gt_full must be [b0s, the same DWIs as --gt]; "
                    f"inferred nb0={nb0} but gradient table has {n_b0_table} b0s"
                )
    denoised_native, sigma = mppca(
        noisy_xyzv, patch_radius=patch_radius, return_sigma=True
    )
    denoised_native = np.asarray(denoised_native, dtype=np.float32)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "denoised_native.npy"), denoised_native)
    np.save(os.path.join(out_dir, "sigma.npy"), sigma)
    image_metrics = evaluate_image_canonical(
        denoised_native,
        gt_xyzv,
        roi_threshold=metrics_roi_threshold,
        n_volumes=nv,
    )
    save_image_metrics(image_metrics, out_dir)
    _metrics, _metrics_roi = primary_metrics(image_metrics)
    logging.info(
        "MP-PCA ROI mask: %s voxels (%.1f%%); clip PSNR %.4f / PSNR-ROI %.4f",
        image_metrics["roi_voxels"],
        image_metrics["roi_pct"],
        _metrics["psnr"],
        _metrics_roi["psnr"],
    )
    # denoised.npy is the primary (clip) array. rescale_* arguments are recorded
    # and ignored: image protocol v2 always reports clip and rescale_per_volume.
    denoised = apply_primary_postprocess(denoised_native)
    np.save(os.path.join(out_dir, "denoised.npy"), denoised)

    if bvecs_path and nb0 is not None and norm_params is not None:
        bvals, bvecs = bvals_bvecs_truncated_from_dbrain_matrix(
            bvecs_path, bvalue=bvalue, n_volumes=nb0 + nv
        )
        try:
            dti = evaluate_dti_canonical(
                denoised_native,
                gt_full_xyzv,
                norm_params,
                bvals,
                bvecs,
                nb0=nb0,
                roi_threshold=metrics_roi_threshold,
            )
        except Exception as exc:
            logging.warning("DTI metrics skipped: %s", exc)
            dti = {
                "fa_mae": None,
                "md_mae": None,
                "ad_mae": None,
                "rd_mae": None,
                "dti_reference": "clean_gt",
                "dti_skipped_reason": str(exc),
            }
    else:
        dti = {
            "fa_mae": None,
            "md_mae": None,
            "ad_mae": None,
            "rd_mae": None,
            "dti_reference": "clean_gt",
            "dti_skipped_reason": "dti_requires_bvecs_gt_full_and_norm_params",
        }
    save_dti_metrics(dti, out_dir)
    save_run_manifest(
        out_dir=out_dir,
        seed=None,
        reproducible=None,
        runtime_device="cpu",
        config={
            "dataset": "dbrain",
            "architecture": "mppca",
            "backend": "dipy_localpca",
            "patch_radius": int(patch_radius),
        },
        metrics_policy=canonical_metrics_policy(
            reference_name="clean_gt",
            roi_threshold=metrics_roi_threshold,
            ignored_flags={
                "rescale_to_01": rescale_to_01,
                "rescale_mode": rescale_mode,
                "clip_to_range": clip_to_range,
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MP-PCA baseline")
    parser.add_argument("--noisy", required=True, help="Path to noisy .npy (X,Y,Z,V)")
    parser.add_argument("--gt", required=True, help="Path to GT .npy (X,Y,Z,V)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--patch-radius", type=int, default=2)
    parser.add_argument(
        "--bvecs-path",
        default=None,
        help="HCP-style b-matrix text file (same as DBrainDataLoader); enables DTI MAE",
    )
    parser.add_argument("--bvalue", type=float, default=2500.0)
    parser.add_argument(
        "--metrics-roi-threshold",
        type=float,
        default=0.02,
        help="ROI for DTI MAE (voxels where GT > threshold on any channel); use negative to disable",
    )
    parser.add_argument(
        "--norm-params",
        default=None,
        help="Optional .npy with per-volume (min,max) normalization params for DTI de-normalization",
    )
    parser.add_argument(
        "--gt-full",
        default=None,
        help="Normalized [b0s, DWIs] .npy matching --gt on the DWI channels; required for DTI",
    )
    parser.add_argument("--no-rescale-to-01", action="store_true")
    parser.add_argument(
        "--rescale-mode", default="per_volume", choices=["per_volume", "match_gt"]
    )
    parser.add_argument("--no-clip-to-range", action="store_true")
    args = parser.parse_args()

    noisy = np.load(args.noisy)
    gt = np.load(args.gt)
    norm_params = np.load(args.norm_params) if args.norm_params else None
    gt_full = np.load(args.gt_full) if args.gt_full else None
    roi_thr = None if args.metrics_roi_threshold < 0 else args.metrics_roi_threshold
    run_mppca(
        noisy,
        gt,
        args.out_dir,
        patch_radius=args.patch_radius,
        bvecs_path=args.bvecs_path,
        bvalue=args.bvalue,
        metrics_roi_threshold=roi_thr,
        rescale_to_01=not bool(args.no_rescale_to_01),
        rescale_mode=str(args.rescale_mode),
        clip_to_range=not bool(args.no_clip_to_range),
        norm_params=norm_params,
        gt_full_xyzv=gt_full,
    )
