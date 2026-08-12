#!/usr/bin/env python3
"""DL → MP-PCA cascade experiment (reuse-only; no training / no re-export).

Takes existing physical-intensity Hybrid RGS arrays, applies DIPY MP-PCA after
fixed-param re-normalization to [0, 1], and compares cascade arms against
standalone MP-PCA and DL-only arms.

Usage (from DWMRI/src, CPU-ok)::

  python -m paper_eval.cascade_mppca --dataset stanford --stage cascade
  python -m paper_eval.cascade_mppca --dataset dbrain --stage cascade
  python -m paper_eval.cascade_mppca --dataset stanford --stage metrics
  python -m paper_eval.cascade_mppca --dataset dbrain --stage metrics
  python -m paper_eval.cascade_mppca --stage summarize
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from dipy.denoise.localpca import mppca
from dipy.io.image import load_nifti

from paper_eval.dti_metrics import save_dti_metrics, try_compute_dti_errors
from paper_eval.export_denoised import recover_stanford_norm_params, save_arm
from utils.data import apply_normalization, invert_normalization
from utils.eval_protocol import (
    apply_reconstruction_eval_protocol,
    compute_roi_mask,
    metrics_policy_dict,
    save_run_manifest,
    summarize_roi,
)
from utils.metrics import compute_metrics, save_metrics

logging.basicConfig(level=logging.INFO)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "tmp" / "paper_final_k16_dl_mppca"
DEFAULT_STANFORD_SRC = ROOT / "tmp" / "paper_final_k16_stanford_fixels" / "arrays"
DEFAULT_DBRAIN_SRC = ROOT / "tmp" / "paper_final_k16_dbrain_exports" / "arrays"
DEFAULT_DBRAIN_NORM = ROOT / "tmp" / "paper_final_shared_npy" / "norm_params.npy"

# D-Brain paper crop (must match stage_dbrain_baseline_arrays).
DBRAIN_NB0 = 6
DBRAIN_TX, DBRAIN_TY, DBRAIN_TZ = 128, 128, 96
DBRAIN_TAKE_VOLUMES = 66

SOURCE_ARMS = ("noisy", "mppca", "drcnet3d", "restormer3d")
CASCADE_PAIRS = (
    ("drcnet3d", "drcnet3d_mppca"),
    ("restormer3d", "restormer3d_mppca"),
)
ALL_ARMS = SOURCE_ARMS + tuple(out for _, out in CASCADE_PAIRS)


def _require(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"MISSING {what}: {path}")
    return path


def _arm_npy(arrays_root: Path, arm: str) -> Path:
    return arrays_root / arm / f"denoised_{arm}.npy"


def _load_btable(arm_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    bvals = np.loadtxt(arm_dir / "bvals").ravel().astype(np.float64)
    bvecs = np.loadtxt(arm_dir / "bvecs").astype(np.float64)
    if bvecs.ndim == 1:
        raise ValueError(f"unexpected 1D bvecs in {arm_dir}")
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T  # on-disk FSL is 3×V
    return bvals, bvecs


def _load_affine(arm_dir: Path, arm: str) -> np.ndarray:
    nii = arm_dir / f"denoised_{arm}.nii.gz"
    if nii.is_file():
        _, affine = load_nifti(str(nii))
        return np.asarray(affine, dtype=np.float64)
    logging.warning("No nifti for %s; using 1.4mm identity affine", arm_dir)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = affine[1, 1] = affine[2, 2] = 1.4
    return affine


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _stage_source_arm(src_arrays: Path, out_arrays: Path, arm: str) -> None:
    src_dir = src_arrays / arm
    npy = _require(_arm_npy(src_arrays, arm), f"{arm} array")
    out_dir = out_arrays / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    _link_or_copy(npy, out_dir / npy.name)
    for name in (
        "bvals",
        "bvecs",
        f"denoised_{arm}.nii.gz",
        "norm_params.npy",
        "sigma.npy",
    ):
        cand = src_dir / name
        if cand.is_file():
            _link_or_copy(cand, out_dir / name)


def _load_norm_params(
    dataset: str,
    src_arrays: Path,
    norm_params_path: Optional[Path],
    n_volumes: int,
) -> np.ndarray:
    if norm_params_path is not None:
        path = _require(norm_params_path, "norm_params")
        params = np.load(path)
    elif dataset == "stanford":
        cand = src_arrays / "noisy" / "norm_params.npy"
        if cand.is_file():
            params = np.load(cand)
        else:
            logging.warning(
                "Stanford norm_params.npy missing; recovering via recover_stanford_norm_params"
            )
            params_list, _ = recover_stanford_norm_params(n_volumes)
            params = np.asarray(params_list, dtype=np.float64)
    else:
        path = _require(DEFAULT_DBRAIN_NORM, "D-Brain norm_params")
        params = np.load(path)
    params = np.asarray(params, dtype=np.float64)
    if params.ndim != 2 or params.shape[1] != 2:
        raise ValueError(f"norm_params must be (V,2), got {params.shape}")
    if len(params) < n_volumes:
        raise ValueError(f"norm_params length {len(params)} < volume count {n_volumes}")
    return params[:n_volumes]


def cascade_dataset(
    dataset: str,
    src_arrays: Path,
    out_root: Path,
    *,
    patch_radius: int = 2,
    norm_params_path: Optional[Path] = None,
) -> None:
    """Symlink source arms + write cascade DL→MP-PCA arms under out_root."""
    out_arrays = out_root / "arrays" / dataset
    out_arrays.mkdir(parents=True, exist_ok=True)

    for arm in SOURCE_ARMS:
        logging.info("Staging source arm %s/%s", dataset, arm)
        _stage_source_arm(src_arrays, out_arrays, arm)

    # Sidecars for save_arm from a DL arm (bvals/bvecs/affine).
    sidecar_arm = "drcnet3d"
    sidecar_dir = src_arrays / sidecar_arm
    _require(sidecar_dir / "bvals", f"{dataset} bvals")
    _require(sidecar_dir / "bvecs", f"{dataset} bvecs")
    bvals, bvecs = _load_btable(sidecar_dir)
    affine = _load_affine(sidecar_dir, sidecar_arm)
    nb0 = int(np.sum(bvals < 50))
    if dataset == "dbrain":
        if nb0 != DBRAIN_NB0:
            raise ValueError(f"D-Brain expected nb0={DBRAIN_NB0}, got {nb0}")
    n_volumes = int(bvals.shape[0])
    norm_params = _load_norm_params(dataset, src_arrays, norm_params_path, n_volumes)
    # Persist norm_params next to arrays for metrics stage.
    np.save(out_arrays / "norm_params.npy", norm_params)

    for src_arm, out_arm in CASCADE_PAIRS:
        src_npy = _require(_arm_npy(src_arrays, src_arm), f"{src_arm} cascade source")
        logging.info(
            "Cascade %s → %s (dataset=%s, patch_radius=%d)",
            src_arm,
            out_arm,
            dataset,
            patch_radius,
        )
        dl_phys = np.load(src_npy).astype(np.float32)
        if dl_phys.ndim != 4:
            raise ValueError(f"{src_npy} expected 4D, got {dl_phys.shape}")
        if dl_phys.shape[-1] != n_volumes:
            raise ValueError(
                f"{src_npy} V={dl_phys.shape[-1]} != bvals length {n_volumes}"
            )
        if dataset == "dbrain":
            if dl_phys.shape[:3] != (DBRAIN_TX, DBRAIN_TY, DBRAIN_TZ):
                raise ValueError(
                    f"D-Brain shape {dl_phys.shape[:3]} != "
                    f"({DBRAIN_TX},{DBRAIN_TY},{DBRAIN_TZ})"
                )
            # DWI-only PCA; preserve b0s from the DL arm.
            dwi_01 = apply_normalization(
                dl_phys[..., nb0:].astype(np.float64), norm_params[nb0:]
            )
            dwi_den_01, sigma = mppca(
                dwi_01.astype(np.float64),
                patch_radius=patch_radius,
                return_sigma=True,
            )
            dwi_phys = invert_normalization(
                dwi_den_01.astype(np.float64), norm_params[nb0:]
            )
            vol_phys = np.concatenate([dl_phys[..., :nb0], dwi_phys], axis=-1).astype(
                np.float32
            )
        else:
            # Stanford: full 4D MP-PCA (incl. b0s), same as export_mppca.
            vol_01 = apply_normalization(dl_phys.astype(np.float64), norm_params)
            denoised_01, sigma = mppca(
                vol_01.astype(np.float64),
                patch_radius=patch_radius,
                return_sigma=True,
            )
            vol_phys = invert_normalization(
                denoised_01.astype(np.float64), norm_params
            ).astype(np.float32)

        out_dir = out_arrays / out_arm
        save_arm(str(out_dir), out_arm, vol_phys, affine, bvals, bvecs, nb0)
        np.save(out_dir / "sigma.npy", sigma)
        logging.info("Wrote cascade arm %s shape=%s", out_arm, vol_phys.shape)


def _resolve_gt_phys(
    dataset: str, src_arrays: Path, out_arrays: Path, norm_params: np.ndarray
) -> Tuple[np.ndarray, str]:
    """Return (gt_phys, reference_name)."""
    if dataset == "dbrain":
        gt_path = src_arrays / "gt" / "denoised_gt.npy"
        if not gt_path.is_file():
            # Fall back to shared [0,1] GT + invert.
            shared = ROOT / "tmp" / "paper_final_shared_npy" / "gt_full_xyzv.npy"
            _require(shared, "D-Brain shared GT")
            gt_01 = np.load(shared).astype(np.float32)
            gt_phys = invert_normalization(gt_01.astype(np.float64), norm_params)
            return gt_phys.astype(np.float32), "clean_gt"
        return np.load(gt_path).astype(np.float32), "clean_gt"

    # Stanford: self-reference (acquired volume staged as noisy).
    noisy = out_arrays / "noisy" / "denoised_noisy.npy"
    _require(noisy, "Stanford noisy/self-reference")
    return np.load(noisy).astype(np.float32), "self_reference_noisy"


def evaluate_arm(
    dataset: str,
    arm: str,
    pred_phys: np.ndarray,
    gt_phys: np.ndarray,
    norm_params: np.ndarray,
    out_dir: Path,
    *,
    bvals: Optional[np.ndarray],
    bvecs: Optional[np.ndarray],
    compute_dti: bool,
    metrics_roi_threshold: float = 0.02,
    patch_radius: Optional[int] = None,
    reference_name: str = "clean_gt",
) -> Dict[str, Any]:
    """Bug-5 metrics recipe: fixed renorm → eval protocol → ROI; DTI on physical."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_01 = apply_normalization(pred_phys.astype(np.float64), norm_params)
    gt_01 = apply_normalization(gt_phys.astype(np.float64), norm_params)
    pred_eval = apply_reconstruction_eval_protocol(
        pred_01,
        gt_01,
        rescale_to_01=True,
        rescale_mode="per_volume",
        clip_to_range=True,
    )
    metrics = compute_metrics(gt_01, pred_eval)
    save_metrics(metrics, str(out_dir), filename="metrics.json")

    roi_mask = compute_roi_mask(gt_01, metrics_roi_threshold)
    metrics_roi: Optional[Dict[str, Any]] = None
    if roi_mask is not None:
        n_roi, roi_pct = summarize_roi(roi_mask)
        logging.info("%s/%s ROI: %s voxels (%.1f%%)", dataset, arm, n_roi, roi_pct)
        metrics_roi = compute_metrics(gt_01, pred_eval, mask=roi_mask)
        save_metrics(metrics_roi, str(out_dir), filename="metrics_roi.json")

    dti: Dict[str, Any]
    if compute_dti and bvals is not None and bvecs is not None:
        # Match mppca_run: invert eval-protocol output before DTI.
        den_for_dti = invert_normalization(pred_eval.astype(np.float64), norm_params)
        gt_for_dti = invert_normalization(gt_01.astype(np.float64), norm_params)
        dti = try_compute_dti_errors(
            den_for_dti,
            gt_for_dti,
            bvals,
            bvecs,
            roi_threshold=metrics_roi_threshold,
        )
    else:
        dti = {
            "fa_mae": None,
            "md_mae": None,
            "ad_mae": None,
            "rd_mae": None,
            "dti_reference": reference_name,
            "dti_skipped_reason": "dti_disabled_for_dataset"
            if not compute_dti
            else "no_bvals_bvecs",
        }
    save_dti_metrics(dti, str(out_dir))

    config: Dict[str, Any] = {
        "dataset": dataset,
        "architecture": arm,
        "backend": "cascade_mppca_eval",
    }
    if patch_radius is not None and arm.endswith("_mppca") and arm != "mppca":
        config["cascade_patch_radius"] = int(patch_radius)
    save_run_manifest(
        out_dir=str(out_dir),
        seed=None,
        reproducible=None,
        runtime_device="cpu",
        config=config,
        metrics_policy=metrics_policy_dict(
            reference_name=reference_name,
            rescale_to_01=True,
            rescale_mode="per_volume",
            clip_to_range=True,
            roi_threshold=metrics_roi_threshold,
        ),
    )
    return {
        "dataset": dataset,
        "arm": arm,
        "reference_name": reference_name,
        "metrics": metrics,
        "metrics_roi": metrics_roi or {},
        "dti": dti,
    }


def metrics_dataset(
    dataset: str,
    src_arrays: Path,
    out_root: Path,
    *,
    patch_radius: int = 2,
    metrics_roi_threshold: float = 0.02,
) -> List[Dict[str, Any]]:
    out_arrays = out_root / "arrays" / dataset
    metrics_root = out_root / "metrics" / dataset
    metrics_root.mkdir(parents=True, exist_ok=True)

    norm_path = out_arrays / "norm_params.npy"
    if not norm_path.is_file():
        # Allow metrics-only if cascade already wrote params elsewhere / recover.
        sample = _require(_arm_npy(out_arrays, "drcnet3d"), "staged drcnet3d")
        n_vol = int(np.load(sample, mmap_mode="r").shape[-1])
        norm_params = _load_norm_params(dataset, src_arrays, None, n_vol)
        np.save(norm_path, norm_params)
    else:
        norm_params = np.load(norm_path)

    gt_phys, reference_name = _resolve_gt_phys(
        dataset, src_arrays, out_arrays, norm_params
    )
    compute_dti = dataset == "dbrain"
    bvals, bvecs = _load_btable(out_arrays / "drcnet3d")

    rows: List[Dict[str, Any]] = []
    for arm in ALL_ARMS:
        npy = _require(_arm_npy(out_arrays, arm), f"{dataset}/{arm} for metrics")
        pred = np.load(npy).astype(np.float32)
        if pred.shape != gt_phys.shape:
            raise ValueError(f"{arm} shape {pred.shape} != GT shape {gt_phys.shape}")
        logging.info("Metrics %s/%s", dataset, arm)
        row = evaluate_arm(
            dataset,
            arm,
            pred,
            gt_phys,
            norm_params,
            metrics_root / arm,
            bvals=bvals,
            bvecs=bvecs,
            compute_dti=compute_dti,
            metrics_roi_threshold=metrics_roi_threshold,
            patch_radius=patch_radius,
            reference_name=reference_name,
        )
        rows.append(row)
    return rows


def _flatten_row(row: Dict[str, Any]) -> Dict[str, Any]:
    m = row.get("metrics") or {}
    mr = row.get("metrics_roi") or {}
    d = row.get("dti") or {}
    return {
        "dataset": row["dataset"],
        "arm": row["arm"],
        "reference_name": row.get("reference_name"),
        "psnr": m.get("psnr"),
        "ssim": m.get("ssim"),
        "mse": m.get("mse"),
        "psnr_roi": mr.get("psnr"),
        "ssim_roi": mr.get("ssim"),
        "mse_roi": mr.get("mse"),
        "fa_mae": d.get("fa_mae"),
        "md_mae": d.get("md_mae"),
        "ad_mae": d.get("ad_mae"),
        "rd_mae": d.get("rd_mae"),
        "dti_skipped_reason": d.get("dti_skipped_reason"),
    }


def write_summary_csv(out_root: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    tables = out_root / "paper_tables"
    tables.mkdir(parents=True, exist_ok=True)
    path = tables / "cascade_summary.csv"
    flat = [_flatten_row(r) for r in rows]
    if not flat:
        raise ValueError("no metric rows to summarize")
    fieldnames = list(flat[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat)
    json_path = tables / "cascade_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(flat, f, indent=2)
    logging.info("Wrote %s (%d rows)", path, len(flat))
    return path


def collect_metric_rows(out_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset in ("stanford", "dbrain"):
        mroot = out_root / "metrics" / dataset
        if not mroot.is_dir():
            continue
        for arm in ALL_ARMS:
            mpath = mroot / arm / "metrics.json"
            if not mpath.is_file():
                continue
            with open(mpath, encoding="utf-8") as f:
                metrics = json.load(f)
            roi_path = mroot / arm / "metrics_roi.json"
            metrics_roi: Dict[str, Any] = {}
            if roi_path.is_file():
                with open(roi_path, encoding="utf-8") as f:
                    metrics_roi = json.load(f)
            dti_path = mroot / arm / "dti_metrics.json"
            dti: Dict[str, Any] = {}
            if dti_path.is_file():
                with open(dti_path, encoding="utf-8") as f:
                    dti = json.load(f)
            rows.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "reference_name": "clean_gt"
                    if dataset == "dbrain"
                    else "self_reference_noisy",
                    "metrics": metrics,
                    "metrics_roi": metrics_roi,
                    "dti": dti,
                }
            )
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="DL → MP-PCA cascade (reuse-only)")
    parser.add_argument(
        "--dataset",
        choices=("stanford", "dbrain"),
        default=None,
        help="Required for cascade/metrics stages",
    )
    parser.add_argument(
        "--stage",
        choices=("cascade", "metrics", "summarize", "all"),
        default="all",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stanford-src", type=Path, default=DEFAULT_STANFORD_SRC)
    parser.add_argument("--dbrain-src", type=Path, default=DEFAULT_DBRAIN_SRC)
    parser.add_argument(
        "--norm-params",
        type=Path,
        default=None,
        help="Override norm_params.npy (else dataset defaults)",
    )
    parser.add_argument("--patch-radius", type=int, default=2)
    parser.add_argument("--metrics-roi-threshold", type=float, default=0.02)
    args = parser.parse_args(argv)

    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "runs").mkdir(parents=True, exist_ok=True)

    if args.stage == "summarize":
        write_summary_csv(out_root, collect_metric_rows(out_root))
        return

    if args.dataset is None:
        raise SystemExit("--dataset is required for cascade/metrics/all")

    src = args.stanford_src if args.dataset == "stanford" else args.dbrain_src
    if not src.is_dir():
        raise FileNotFoundError(f"MISSING source arrays dir: {src}")

    for arm in SOURCE_ARMS:
        _require(_arm_npy(src, arm), f"{args.dataset}/{arm}")

    if args.stage in ("cascade", "all"):
        cascade_dataset(
            args.dataset,
            src,
            out_root,
            patch_radius=int(args.patch_radius),
            norm_params_path=args.norm_params,
        )
    if args.stage in ("metrics", "all"):
        metrics_dataset(
            args.dataset,
            src,
            out_root,
            patch_radius=int(args.patch_radius),
            metrics_roi_threshold=float(args.metrics_roi_threshold),
        )
        write_summary_csv(out_root, collect_metric_rows(out_root))


if __name__ == "__main__":
    main()
