import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from utils.data import rescale_reconstruction_to_01
from utils.experiment_runtime import hardware_info
from utils.metrics import compute_metrics, save_metrics

IMAGE_PROTOCOL_VERSION = 2
PRIMARY_POSTPROCESS = "clip"
SSIM_WINDOW = 7
POSTPROCESS_VARIANTS = {
    "clip": {
        "rescale_to_01": False,
        "rescale_mode": "per_volume",
        "clip_to_range": True,
    },
    "rescale_per_volume": {
        "rescale_to_01": True,
        "rescale_mode": "per_volume",
        "clip_to_range": True,
    },
}
LEGACY_RESCALE_FLAGS = ("rescale_to_01", "rescale_mode", "clip_to_range")


def apply_reconstruction_eval_protocol(
    reconstructed_xyzv: np.ndarray,
    reference_xyzv: np.ndarray,
    *,
    rescale_to_01: bool,
    rescale_mode: str,
    clip_to_range: bool,
) -> np.ndarray:
    """Apply a single canonical post-processing policy before metrics."""
    out = reconstructed_xyzv
    if rescale_to_01:
        ref = reference_xyzv if rescale_mode == "match_gt" else None
        out = rescale_reconstruction_to_01(out, mode=rescale_mode, reference=ref)
    if clip_to_range:
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def compute_roi_mask(
    reference_xyzv: np.ndarray, threshold: Optional[float]
) -> Optional[np.ndarray]:
    if threshold is None:
        return None
    return (reference_xyzv > float(threshold)).any(axis=-1)


def metrics_policy_dict(
    *,
    reference_name: str,
    rescale_to_01: bool,
    rescale_mode: str,
    clip_to_range: bool,
    roi_threshold: Optional[float],
) -> Dict[str, Any]:
    return {
        "reference_name": reference_name,
        "rescale_to_01": bool(rescale_to_01),
        "rescale_mode": str(rescale_mode),
        "clip_to_range": bool(clip_to_range),
        "metrics_roi_threshold": roi_threshold,
    }


def save_run_manifest(
    *,
    out_dir: str,
    filename: str = "run_manifest.json",
    seed: Optional[int],
    reproducible: Optional[bool],
    runtime_device: str,
    config: Dict[str, Any],
    metrics_policy: Dict[str, Any],
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "seed": seed,
        "reproducible": reproducible,
        "runtime_device": runtime_device,
        "hardware": hardware_info(runtime_device),
        "config": config,
        "metrics_policy": metrics_policy,
    }
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logging.info("Saved run manifest: %s", path)
    return path


def summarize_roi(mask: Optional[np.ndarray]) -> Tuple[int, float]:
    if mask is None:
        return 0, 0.0
    n_roi = int(np.sum(mask))
    pct = float(100.0 * n_roi / mask.size) if mask.size else 0.0
    return n_roi, pct


def validate_image_eval_inputs(
    reference_xyzv: np.ndarray, *, roi_threshold: Optional[float], n_volumes: int
) -> int:
    """Fail fast on layout or ROI config errors; return the ROI voxel count.

    The last axis must be the diffusion volumes (``(X, Y, Z, V)``). A transposed
    array such as MD-S2S ``(Z, V, X, Y)`` fails here instead of being scored.
    """
    ref = np.asarray(reference_xyzv)
    if ref.ndim != 4:
        raise ValueError(f"image_eval_expects_4d ref={ref.shape}")
    if ref.shape[-1] != int(n_volumes):
        raise ValueError(
            f"image_eval_layout ref={ref.shape} expected {int(n_volumes)} volumes "
            "on the last axis (X,Y,Z,V)"
        )
    if roi_threshold is None:
        raise ValueError("image_eval_requires_roi_threshold")
    n_roi = int(compute_roi_mask(ref, roi_threshold).sum())
    if n_roi == 0:
        raise ValueError("image_eval_empty_roi")
    return n_roi


def _roi_bbox_fits_ssim(mask: np.ndarray) -> bool:
    """True when the ROI bounding box can hold the default SSIM window."""
    spatial = np.asarray(mask, dtype=bool)
    if spatial.ndim == 4:
        spatial = spatial.any(axis=-1)
    idx = np.where(spatial)
    if idx[0].size == 0:
        return False
    spans = [int(axis.max() - axis.min() + 1) for axis in idx]
    return min(spans) >= SSIM_WINDOW


def _reject_nan_metrics(
    metrics: Dict[str, Any], *, allow_nan_ssim: bool, variant: str
) -> None:
    # TODO: tech debt — ssim() returns 0 on failure; evaluate_image_canonical cannot detect it
    for key, value in metrics.items():
        if np.isnan(value) and not (allow_nan_ssim and key == "ssim"):
            raise ValueError(f"image_eval_nan_metric variant={variant} key={key}")


def evaluate_image_canonical(
    native_xyzv: np.ndarray,
    reference_xyzv: np.ndarray,
    *,
    roi_threshold: Optional[float],
    n_volumes: int,
) -> Dict[str, Any]:
    """PSNR/SSIM/MSE (full and Omega_ROI^eval) for every post-process variant.

    ``native_xyzv`` must be captured BEFORE any rescale or clip. ``clip`` is the
    paper number; ``rescale_per_volume`` maps each volume by its own min/max
    (appendix).
    """
    native, ref = np.asarray(native_xyzv), np.asarray(reference_xyzv)
    if native.shape != ref.shape:
        raise ValueError(
            f"image_eval_shape_mismatch native={native.shape} ref={ref.shape}"
        )
    n_roi = validate_image_eval_inputs(
        ref, roi_threshold=roi_threshold, n_volumes=n_volumes
    )
    if not np.isfinite(native).all():
        raise ValueError("image_eval_non_finite_output")
    roi = compute_roi_mask(ref, roi_threshold)
    variants: Dict[str, Any] = {}
    for name, policy in POSTPROCESS_VARIANTS.items():
        out = apply_reconstruction_eval_protocol(native, ref, **policy)
        full = compute_metrics(ref, out)
        in_roi = compute_metrics(ref, out, mask=roi)
        # A crop smaller than the SSIM window cannot be scored; paper volumes are larger.
        small_roi = not _roi_bbox_fits_ssim(roi)
        _reject_nan_metrics(full, allow_nan_ssim=False, variant=name)
        _reject_nan_metrics(in_roi, allow_nan_ssim=small_roi, variant=name)
        variants[name] = {"full": full, "roi": in_roi}
    return {
        "image_protocol_version": IMAGE_PROTOCOL_VERSION,
        "primary_postprocess": PRIMARY_POSTPROCESS,
        "roi_threshold": float(roi_threshold),
        "roi_voxels": n_roi,
        "roi_pct": float(100.0 * n_roi / roi.size),
        "variants": variants,
    }


def primary_metrics(
    image_metrics: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(full, roi)`` dicts for the primary post-process (clip)."""
    prim = image_metrics["variants"][image_metrics["primary_postprocess"]]
    return prim["full"], prim["roi"]


def apply_primary_postprocess(native_xyzv: np.ndarray) -> np.ndarray:
    """Array shown in figures; never feed it back into metrics."""
    return apply_reconstruction_eval_protocol(
        native_xyzv, None, **POSTPROCESS_VARIANTS[PRIMARY_POSTPROCESS]
    )


def save_image_metrics(image_metrics: Dict[str, Any], metrics_dir: str) -> None:
    """Write primary clip metrics plus the full variant record."""
    full, roi = primary_metrics(image_metrics)
    save_metrics(full, metrics_dir, filename="metrics.json")
    save_metrics(roi, metrics_dir, filename="metrics_roi.json")
    path = os.path.join(metrics_dir, "image_metrics.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(image_metrics, fh, indent=2)
    logging.info("Saved image metrics (protocol v%s): %s", IMAGE_PROTOCOL_VERSION, path)


def legacy_rescale_flags(reconstruct_cfg: Any) -> Dict[str, Any]:
    """Config flags that image protocol v2 no longer applies."""
    if reconstruct_cfg is None:
        return {}
    get = (
        reconstruct_cfg.get
        if isinstance(reconstruct_cfg, dict)
        else (lambda k: getattr(reconstruct_cfg, k, None))
    )
    return {k: get(k) for k in LEGACY_RESCALE_FLAGS if get(k) is not None}


# TODO: tech debt — reconstruct.rescale_to_01/rescale_mode/clip_to_range are inert for image metrics (protocol v2); remove them from configs, paper_manifest_final.yaml, validate_protocol_final.py and rerun_k16_*.sh
def canonical_metrics_policy(
    *,
    reference_name: str,
    roi_threshold: Optional[float],
    ignored_flags: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Manifest policy for image protocol v2 (clip primary, rescale in the appendix)."""
    ignored = dict(ignored_flags or {})
    if ignored.get("rescale_to_01"):
        logging.warning(
            "reconstruct.rescale_to_01=true ignored: image protocol v%d reports "
            "clip (primary) and rescale_per_volume (appendix)",
            IMAGE_PROTOCOL_VERSION,
        )
    return {
        **metrics_policy_dict(
            reference_name=reference_name,
            rescale_to_01=False,
            rescale_mode="none",
            clip_to_range=True,
            roi_threshold=roi_threshold,
        ),
        "image_protocol_version": IMAGE_PROTOCOL_VERSION,
        "primary_postprocess": PRIMARY_POSTPROCESS,
        "postprocess_variants": list(POSTPROCESS_VARIANTS),
        "ignored_config_flags": ignored,
    }


def canonical_image_fields(
    image_metrics: Optional[Dict[str, Any]],
    metrics_policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collector view: post-process behind metrics.json plus the appendix variant."""
    if (image_metrics or {}).get("image_protocol_version") == IMAGE_PROTOCOL_VERSION:
        resc = image_metrics["variants"]["rescale_per_volume"]
        return {
            "image_protocol_version": IMAGE_PROTOCOL_VERSION,
            "image_postprocess": image_metrics["primary_postprocess"],
            "psnr_rescale": resc["full"]["psnr"],
            "psnr_roi_rescale": resc["roi"]["psnr"],
        }
    pol = metrics_policy or {}
    if pol.get("rescale_to_01"):
        label = f"rescale_{pol.get('rescale_mode', 'per_volume')}"
    elif pol:
        label = "clip" if pol.get("clip_to_range") else "none"
    else:
        label = None
    return {
        "image_protocol_version": None,
        "image_postprocess": label,
        "psnr_rescale": None,
        "psnr_roi_rescale": None,
    }
