"""D-Brain image metrics under image protocol v2 (clip primary, rescale appendix).

Rows that can be scored on CPU today are listed in ``experiments/dbrain_image_rows.yaml``.
The clean reference (crop, b0 count, noise seed, ROI) comes from
``experiments/dbrain_dti_rows.yaml``. Noisy-input rows also report canonical DTI v2.

Usage (from DWMRI/):
  uv run python -m paper_eval.dbrain_image_rows \\
    --inventory experiments/dbrain_image_rows.yaml --out-dir tmp/image_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np
import yaml

from paper_eval.dbrain_dti_rows import PAPER_SIGMAS, load_inventory, load_reference
from paper_eval.dti_metrics import evaluate_dti_canonical
from paper_eval.noise_provenance import check_noise_realization
from utils.eval_protocol import evaluate_image_canonical
from utils.noise import add_noise

SOURCE_KINDS = ("noisy_input", "dwi01_npy", "nifti_fov01")
MAX_NORMALIZED = 5.0  # physical D-Brain intensities are in the hundreds
METRIC_KEYS = ("psnr", "ssim", "mse")
OUTPUT_FIELDS = (
    "id",
    "label",
    "sigma",
    "source_kind",
    "source_path",
    "image_protocol_version",
    "primary_postprocess",
    "roi_voxels",
    "clip_psnr",
    "clip_ssim",
    "clip_mse",
    "clip_psnr_roi",
    "clip_ssim_roi",
    "clip_mse_roi",
    "rescale_psnr",
    "rescale_ssim",
    "rescale_mse",
    "rescale_psnr_roi",
    "rescale_ssim_roi",
    "rescale_mse_roi",
    "fa_mae",
    "md_mae_mm2_s",
    "dti_protocol_version",
    "noise_corr_expected",
    "noise_corr_alt",
)


def _invalid(row_id: str, reason: str) -> ValueError:
    return ValueError(f"image_inventory_invalid {row_id}: {reason}")


def validate_image_inventory(inv: Dict[str, Any]) -> Dict[str, Any]:
    """Raise ValueError unless every row names a known source and a paper sigma."""
    if not inv.get("reference_inventory"):
        raise _invalid("reference", "missing reference_inventory")
    rows = inv.get("rows") or []
    if not rows:
        raise _invalid("rows", "inventory has no rows")
    seen: set = set()
    for row in rows:
        rid = row.get("id")
        if not rid or rid in seen:
            raise _invalid(str(rid), "missing or duplicate id")
        seen.add(rid)
        if not row.get("label"):
            raise _invalid(rid, "missing label")
        sigma = row.get("sigma")
        if sigma is None or not any(
            math.isclose(float(sigma), s) for s in PAPER_SIGMAS
        ):
            raise _invalid(rid, f"sigma {sigma} not in {PAPER_SIGMAS}")
        src = row.get("source") or {}
        kind = src.get("kind")
        if kind not in SOURCE_KINDS:
            raise _invalid(rid, f"kind {kind!r} not in {SOURCE_KINDS}")
        if kind != "noisy_input" and not src.get("path"):
            raise _invalid(rid, "non-noisy rows need source.path")
    return inv


def load_image_inventory(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        inv = yaml.safe_load(fh)
    return validate_image_inventory(inv)


def noisy_dwi01(ref, sigma: float, *, seed: int, noise_type: str) -> np.ndarray:
    """Runner-identical draw: seed the global RNG, noise the full FOV, then crop.

    The global NumPy RNG state is restored on exit.
    """
    state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        noisy = add_noise(ref.gt_fov01, float(sigma), noise_type=noise_type)
    finally:
        np.random.set_state(state)
    tx, ty, tz = ref.crop
    take = ref.gt_full01.shape[-1]
    return np.ascontiguousarray(noisy[:tx, :ty, :tz, ref.nb0 : take], dtype=np.float32)


def load_arm_dwi01(row: Dict[str, Any], ref, root: Path) -> np.ndarray:
    """Normalized DWIs on the paper crop. Rejects physical-scale arrays."""
    kind = row["source"]["kind"]
    path = root / row["source"]["path"]
    tx, ty, tz = ref.crop
    take = ref.gt_full01.shape[-1]
    g = take - ref.nb0
    if kind == "dwi01_npy":
        arr = np.load(path)
    elif kind == "nifti_fov01":
        arr = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[2] < tz or arr.shape[3] < take:
            raise ValueError(f"image_row_shape_mismatch {row['id']} {arr.shape}")
        arr = arr[:tx, :ty, :tz, ref.nb0 : take]
    else:
        raise ValueError(f"image_row_unknown_kind {row['id']} {kind!r}")
    if tuple(arr.shape) != (tx, ty, tz, g):
        raise ValueError(
            f"image_row_shape_mismatch {row['id']} {arr.shape} != {(tx, ty, tz, g)}"
        )
    if float(np.max(arr)) > MAX_NORMALIZED:
        raise ValueError(
            f"image_row_not_normalized {row['id']} max={float(np.max(arr)):.1f}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _variant_columns(image: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for variant, prefix in (("clip", "clip"), ("rescale_per_volume", "rescale")):
        block = image["variants"][variant]
        for key in METRIC_KEYS:
            out[f"{prefix}_{key}"] = block["full"][key]
            out[f"{prefix}_{key}_roi"] = block["roi"][key]
    return out


def _score_dwi(
    row, dwi01, ref, *, dti: Optional[Dict[str, Any]], noise: Optional[Dict[str, Any]]
):
    g = dwi01.shape[-1]
    image = evaluate_image_canonical(
        dwi01,
        ref.gt_full01[..., ref.nb0 :],
        roi_threshold=ref.roi_threshold,
        n_volumes=g,
    )
    src = row.get("source") or {}
    dti = dti or {}
    noise = noise or {}
    return {
        "id": row["id"],
        "label": row["label"],
        "sigma": float(row["sigma"]),
        "source_kind": src.get("kind"),
        "source_path": src.get("path"),
        "image_protocol_version": image["image_protocol_version"],
        "primary_postprocess": image["primary_postprocess"],
        "roi_voxels": image["roi_voxels"],
        **_variant_columns(image),
        "fa_mae": dti.get("fa_mae"),
        "md_mae_mm2_s": dti.get("md_mae"),
        "dti_protocol_version": dti.get("dti_protocol_version"),
        "noise_corr_expected": noise.get("noise_corr_expected"),
        "noise_corr_alt": noise.get("noise_corr_alt"),
    }


def noise_gap_ok(noise: Dict[str, Any]) -> bool:
    """True when the residual prefers the expected noise seed.

    ``check_noise_realization`` also demands a gap above 0.02. That margin fits a
    residual that still looks like the input noise. A denoiser that removed it
    (Patch2Self: 0.112 vs 0.111 on every slab, while its rescale PSNR matches the
    paper) keeps only the sign of the gap. A wrong seed reverses the sign.
    """
    return float(noise["noise_corr_expected"]) > float(noise["noise_corr_alt"])


def _require_noise_match(row, dwi01, ref, ref_cfg) -> Dict[str, Any]:
    z = ref_cfg.get("noise_check_z")
    noise = check_noise_realization(
        dwi01,
        ref.gt_fov01,
        sigma=float(row["sigma"]),
        expected_seed=int(ref_cfg["noise_seed"]),
        alt_seed=int(ref_cfg["noise_alt_seed"]),
        nb0=ref.nb0,
        crop=ref.crop,
        noise_type=str(ref_cfg.get("noise_type", "rician")),
        roi_threshold=ref.roi_threshold,
        z_range=tuple(z) if z else None,
    )
    if not noise_gap_ok(noise):
        raise ValueError(
            f"noise_realization_mismatch {row['id']}: "
            f"corr(seed {noise['noise_seed_expected']})={noise['noise_corr_expected']:.4f} "
            f"<= corr(seed {noise['noise_seed_alt']})={noise['noise_corr_alt']:.4f}"
        )
    if not noise["noise_realization_ok"]:
        logging.warning(
            "noise_realization_weak %s: corr expected %.4f vs alt %.4f "
            "(expected seed wins, gap below the 0.02 margin)",
            row["id"],
            noise["noise_corr_expected"],
            noise["noise_corr_alt"],
        )
    return noise


def score_image_row(row, ref, ref_cfg, root: Path) -> Dict[str, Any]:
    """Image metrics for one inventory row. Noisy rows also get canonical DTI."""
    kind = row["source"]["kind"]
    if kind == "noisy_input":
        dwi01 = noisy_dwi01(
            ref,
            float(row["sigma"]),
            seed=int(ref_cfg["noise_seed"]),
            noise_type=str(ref_cfg.get("noise_type", "rician")),
        )
        dti = evaluate_dti_canonical(
            dwi01,
            ref.gt_full01,
            ref.norm_params,
            ref.bvals,
            ref.bvecs,
            nb0=ref.nb0,
            roi_threshold=ref.roi_threshold,
        )
        return _score_dwi(row, dwi01, ref, dti=dti, noise=None)
    dwi01 = load_arm_dwi01(row, ref, root)
    noise = _require_noise_match(row, dwi01, ref, ref_cfg)
    return _score_dwi(row, dwi01, ref, dti=None, noise=noise)


def build_image_rows(
    inv: Dict[str, Any],
    root: Path,
    *,
    row_ids: Optional[Sequence[str]] = None,
    ref=None,
    ref_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Score the requested rows. Loads the shared reference unless one is passed."""
    validate_image_inventory(inv)
    if ref is None:
        ref_inv = load_inventory((root / inv["reference_inventory"]).resolve())
        ref_cfg = ref_inv["reference"]
        ref = load_reference(ref_cfg, root)
    if ref_cfg is None:
        raise ValueError("image_rows_require_reference")
    wanted = None if row_ids is None else set(row_ids)
    out = []
    for row in inv["rows"]:
        if wanted is not None and row["id"] not in wanted:
            continue
        scored = score_image_row(row, ref, ref_cfg, root)
        logging.info(
            "%s: clip PSNR %.4f (rescale %.4f), ROI %s",
            row["id"],
            scored["clip_psnr"],
            scored["rescale_psnr"],
            scored["roi_voxels"],
        )
        out.append(scored)
    if wanted is not None and len(out) != len(wanted):
        missing = wanted - {r["id"] for r in out}
        raise ValueError(f"image_rows_unknown_ids {sorted(missing)}")
    return out


def write_outputs(rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dbrain_image_rows.csv"
    json_path = out_dir / "dbrain_image_rows.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OUTPUT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"csv": str(csv_path), "json": str(json_path)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Base for relative paths (default: parent of the inventory's directory).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", default=None, help="Comma-separated row ids subset.")
    args = parser.parse_args(argv)
    inv_path = args.inventory.resolve()
    root = (args.root or inv_path.parents[1]).resolve()
    inv = load_image_inventory(inv_path)
    row_ids = [r.strip() for r in args.rows.split(",")] if args.rows else None
    rows = build_image_rows(inv, root, row_ids=row_ids)
    paths = write_outputs(rows, args.out_dir)
    print(json.dumps({"rows": len(rows), **paths}, indent=2))


if __name__ == "__main__":
    main()
