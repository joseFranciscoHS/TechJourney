import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import dipy.reconst.dti as dti
import numpy as np
from dipy.core.gradients import gradient_table

from paper_eval.export_denoised import assemble_denorm_4d
from utils.data import invert_normalization
from utils.eval_protocol import compute_roi_mask, summarize_roi


def _null_dti_metrics(reason: str, *, reference: str = "clean_gt") -> Dict[str, Any]:
    return {
        "fa_mae": None,
        "md_mae": None,
        "ad_mae": None,
        "rd_mae": None,
        "dti_reference": reference,
        "dti_skipped_reason": str(reason),
    }


def _with_contract(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee a stable JSON contract across all pipelines."""
    out = dict(metrics)
    out.setdefault("fa_mae", None)
    out.setdefault("md_mae", None)
    out.setdefault("ad_mae", None)
    out.setdefault("rd_mae", None)
    out.setdefault("dti_reference", "clean_gt")
    out.setdefault("dti_skipped_reason", None)
    out.setdefault("dti_protocol_version", None)
    return out


PHYSICAL_MD_RANGE_MM2_S = (1e-4, 5e-3)
DTI_PROTOCOL_VERSION = 2
B0_THRESHOLD = 50.0
DTI_FIELDS = ("fa_mae", "md_mae", "ad_mae", "rd_mae")


def canonical_dti_fields(dti: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """FA/MD/AD/RD only when produced by the current canonical protocol, else None."""
    dti = dti or {}
    version = dti.get("dti_protocol_version")
    valid = version == DTI_PROTOCOL_VERSION
    out = {k: (dti.get(k) if valid else None) for k in DTI_FIELDS}
    out["dti_protocol_version"] = version
    return out


def _gt_tissue_md_median(
    gt_xyzv: np.ndarray, bvals: np.ndarray, md_map: np.ndarray
) -> float:
    b0 = np.asarray(gt_xyzv)[..., np.asarray(bvals) <= 50].mean(axis=-1)
    tissue = b0 > 0.1 * np.percentile(b0, 99)
    md = np.asarray(md_map)[tissue]
    md = md[np.isfinite(md)]
    return float(np.median(md)) if md.size else float("nan")


def _assert_gt_dti_physical(gt_xyzv, bvals, g_dti) -> float:
    med = _gt_tissue_md_median(gt_xyzv, bvals, g_dti["md"])
    lo, hi = PHYSICAL_MD_RANGE_MM2_S
    if not (lo <= med <= hi):
        raise ValueError(
            f"dti_gt_sanity_failed: median GT tissue MD={med:.3e} outside [{lo:.0e}, {hi:.0e}] mm^2/s "
            "(check gradient table and b-value units)"
        )
    return med


def compute_dti_maps(data_xyzv: np.ndarray, bvals: np.ndarray, bvecs: np.ndarray):
    gtab = gradient_table(bvals, bvecs=bvecs)
    tenfit = dti.TensorModel(gtab).fit(data_xyzv)
    return {"fa": tenfit.fa, "md": tenfit.md, "ad": tenfit.ad, "rd": tenfit.rd}


def _validate_dti_inputs(
    denoised_xyzv: np.ndarray,
    gt_xyzv: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
) -> Optional[str]:
    if denoised_xyzv.ndim != 4 or gt_xyzv.ndim != 4:
        return "dti_invalid_ndim_expected_4d"
    if denoised_xyzv.shape != gt_xyzv.shape:
        return f"dti_shape_mismatch denoised={denoised_xyzv.shape} gt={gt_xyzv.shape}"
    nv = int(denoised_xyzv.shape[-1])
    if len(bvals) != nv:
        return f"dti_bvals_len_mismatch bvals={len(bvals)} V={nv}"
    if np.asarray(bvecs).shape != (nv, 3):
        return f"dti_bvecs_shape_mismatch bvecs={np.asarray(bvecs).shape} expected=({nv},3)"
    if not np.isfinite(denoised_xyzv).all() or not np.isfinite(gt_xyzv).all():
        return "dti_non_finite_input_values"
    if np.sum(np.asarray(bvals) <= 50) < 1:
        return "dti_requires_b0_volume"
    return None


def _map_sanity(dti_maps: Dict[str, np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    fa = np.asarray(dti_maps["fa"])
    md = np.asarray(dti_maps["md"])
    out["fa_nonfinite"] = int(np.sum(~np.isfinite(fa)))
    out["md_nonfinite"] = int(np.sum(~np.isfinite(md)))
    out["fa_range"] = [float(np.nanmin(fa)), float(np.nanmax(fa))]
    out["md_range"] = [float(np.nanmin(md)), float(np.nanmax(md))]
    return out


def compute_dti_errors(
    denoised_xyzv: np.ndarray,
    gt_xyzv: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    d_dti = compute_dti_maps(denoised_xyzv, bvals, bvecs)
    g_dti = compute_dti_maps(gt_xyzv, bvals, bvecs)
    gt_md = _assert_gt_dti_physical(gt_xyzv, bvals, g_dti)
    if roi_mask is None:
        roi_mask = np.ones_like(g_dti["fa"], dtype=bool)

    def mae(a, b):
        return float(np.mean(np.abs(a[roi_mask] - b[roi_mask])))

    return {
        "fa_mae": mae(d_dti["fa"], g_dti["fa"]),
        "md_mae": mae(d_dti["md"], g_dti["md"]),
        "ad_mae": mae(d_dti["ad"], g_dti["ad"]),
        "rd_mae": mae(d_dti["rd"], g_dti["rd"]),
        "dti_sanity_denoised": _map_sanity(d_dti),
        "dti_sanity_gt": _map_sanity(g_dti),
        "dti_gt_tissue_md_median": gt_md,
    }


def roi_mask_from_gt_threshold(
    gt_xyzv: np.ndarray, roi_threshold: Optional[float]
) -> Optional[np.ndarray]:
    """ROI = voxels where any channel exceeds threshold (same rule as hybrid reconstruct)."""
    if roi_threshold is None:
        return None
    return (gt_xyzv > float(roi_threshold)).any(axis=-1)


def bvals_bvecs_truncated_from_dbrain_matrix(
    bvecs_path: str, bvalue: float, n_volumes: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Load HCP-style b-matrix file and return bvals/bvecs truncated to n_volumes (like hybrid)."""
    from utils.data import DBrainDataLoader

    dl = DBrainDataLoader(
        nii_path="__unused__", bvecs_path=bvecs_path, bvalue=float(bvalue)
    )
    gtab = dl.load_gradient_table()
    bvals = np.asarray(gtab.bvals, dtype=np.float64)[: int(n_volumes)]
    bvecs = np.asarray(gtab.bvecs, dtype=np.float64)[: int(n_volumes)]
    if len(bvals) != int(n_volumes):
        logging.warning(
            "Gradient table length %s != n_volumes %s (truncated)",
            len(gtab.bvals),
            n_volumes,
        )
    return bvals, bvecs


def assemble_canonical_dti_stack(dwi_native_01, gt_full_01, norm_params, *, nb0):
    """Return ``(den_phys, gt_phys)``, each ``(X, Y, Z, nb0 + G)`` as ``[clean GT b0s, DWIs]``.

    ``dwi_native_01`` is the arm output in normalized space, captured before
    ``apply_reconstruction_eval_protocol``. b0 channels always come from the
    clean normalized ground truth.
    """
    if np.asarray(dwi_native_01).ndim != 4 or np.asarray(gt_full_01).ndim != 4:
        raise ValueError("dti_stack_expects_4d")
    if dwi_native_01.shape[:3] != gt_full_01.shape[:3]:
        raise ValueError(
            f"dti_spatial_mismatch native={dwi_native_01.shape} gt={gt_full_01.shape}"
        )
    take = int(nb0) + int(dwi_native_01.shape[-1])
    params = np.asarray(norm_params, dtype=np.float64)
    if gt_full_01.shape[-1] < take or params.shape[0] < take:
        raise ValueError(
            f"dti_window_too_short take={take} gt_V={gt_full_01.shape[-1]} "
            f"norm_params={params.shape[0]}"
        )
    gt01 = np.asarray(gt_full_01[..., :take], dtype=np.float64)
    params = params[:take]
    den_phys = assemble_denorm_4d(dwi_native_01, gt01, int(nb0), take, params)
    gt_phys = invert_normalization(gt01, params)
    return den_phys.astype(np.float64), gt_phys.astype(np.float64)


def evaluate_dti_canonical(
    dwi_native_01,
    gt_full_01,
    norm_params,
    bvals,
    bvecs,
    *,
    nb0,
    roi_threshold=0.02,
):
    """FA/MD/AD/RD MAE vs clean GT with the single D-Brain protocol shared by every arm.

    ``dwi_native_01`` must be captured BEFORE ``apply_reconstruction_eval_protocol``.
    The ROI is ``Omega_ROI^eval``: voxels where any normalized GT DWI exceeds
    ``roi_threshold``. b0s are the clean GT; diffusion volumes stay on the native
    (not per-volume rescaled) scale.
    """
    if norm_params is None:
        raise ValueError("dti_requires_norm_params")
    if roi_threshold is None:
        raise ValueError("dti_requires_roi_threshold")
    nb0 = int(nb0)
    take = nb0 + int(np.asarray(dwi_native_01).shape[-1])
    bvals = np.asarray(bvals, dtype=np.float64)[:take]
    bvecs = np.asarray(bvecs, dtype=np.float64)[:take]
    if (
        nb0 < 1
        or len(bvals) != take
        or np.any(bvals[:nb0] > B0_THRESHOLD)
        or np.any(bvals[nb0:] <= B0_THRESHOLD)
    ):
        raise ValueError(
            f"dti_gradient_window_mismatch nb0={nb0} take={take} "
            f"bvals_head={bvals[: nb0 + 1].tolist()}"
        )
    den_phys, gt_phys = assemble_canonical_dti_stack(
        dwi_native_01, gt_full_01, norm_params, nb0=nb0
    )
    reason = _validate_dti_inputs(den_phys, gt_phys, bvals, bvecs)
    if reason is not None:
        raise ValueError(reason)
    roi = compute_roi_mask(np.asarray(gt_full_01)[..., nb0:take], roi_threshold)
    n_roi, roi_pct = summarize_roi(roi)
    if n_roi == 0:
        raise ValueError("dti_empty_roi")
    out = compute_dti_errors(den_phys, gt_phys, bvals, bvecs, roi_mask=roi)
    out.update(
        dti_reference="clean_gt",
        dti_skipped_reason=None,
        dti_protocol_version=DTI_PROTOCOL_VERSION,
        dti_roi="omega_roi_eval",
        dti_roi_threshold=float(roi_threshold),
        dti_roi_voxels=n_roi,
        dti_roi_pct=roi_pct,
        dti_b0_source="clean_gt",
        dti_dwi_source="native",
        dti_md_units="mm^2/s",
    )
    logging.info(
        "Canonical DTI v%s: ROI %s voxels (%.1f%%), MD median %.3e mm^2/s",
        DTI_PROTOCOL_VERSION,
        n_roi,
        roi_pct,
        out["dti_gt_tissue_md_median"],
    )
    return _with_contract(out)


# TODO: tech debt — legacy ROI on physical GT; only cascade_mppca still calls this
def try_compute_dti_errors(
    denoised_xyzv: np.ndarray,
    gt_xyzv: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    *,
    roi_threshold: Optional[float] = 0.02,
) -> Dict[str, Any]:
    """
    Compute FA/MD/AD/RD MAE vs GT on ROI; on failure return null metrics + reason.
    """
    try:
        nv = int(denoised_xyzv.shape[-1])
        bvals = np.asarray(bvals)[:nv]
        bvecs = np.asarray(bvecs)[:nv]
        reason = _validate_dti_inputs(denoised_xyzv, gt_xyzv, bvals, bvecs)
        if reason is not None:
            return _null_dti_metrics(reason)
        roi = roi_mask_from_gt_threshold(gt_xyzv, roi_threshold)
        out = compute_dti_errors(
            denoised_xyzv.astype(np.float64),
            gt_xyzv.astype(np.float64),
            bvals,
            bvecs,
            roi_mask=roi,
        )
        out["dti_reference"] = "clean_gt"
        out["dti_skipped_reason"] = None
        return _with_contract(out)
    except Exception as exc:
        logging.warning("DTI metrics failed: %s", exc)
        return _null_dti_metrics(str(exc))


def save_dti_metrics(
    metrics: Dict[str, Any], out_dir: str, name: str = "dti_metrics.json"
):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        json.dump(_with_contract(metrics), f, indent=2)
