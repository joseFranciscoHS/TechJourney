"""Per-row D-Brain FA/MD/AD/RD for the manuscript tables (canonical DTI protocol v2).

Every D-Brain row with tensor metrics is listed in ``experiments/dbrain_dti_rows.yaml``.
Rows marked ``ready`` are computed (``array``) or validated (``run_metrics``) through
``evaluate_dti_canonical``; pending rows are emitted with their status and job so the
remaining GPU work is explicit. Diffusivities are reported in mm^2/s.

Usage (from DWMRI/):
  uv run python -m paper_eval.dbrain_dti_rows \\
    --inventory experiments/dbrain_dti_rows.yaml --out-dir tmp/dti_v2
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import dipy
import nibabel as nib
import numpy as np
import yaml

from paper_eval.dti_metrics import DTI_PROTOCOL_VERSION, evaluate_dti_canonical
from paper_eval.noise_provenance import check_noise_realization
from utils.data import (
    DBrainDataLoader,
    apply_normalization,
    invert_normalization,
    normalize_spatial_dimensions_with_params,
)
from utils.eval_protocol import compute_roi_mask
from utils.sequential_windows import is_stale_sequential

STATUSES = ("ready", "pending_cpu", "pending_lightning", "pending_retrain")
SOURCE_KINDS = ("array", "run_metrics")
DTI_TABLES = (
    "main_comparison",
    "objective_controlled_ablation",
    "sampling_ablations",
    "3d_vs_2d",
    "sigma_sweep",
    "film_ablation",
)
PAPER_SIGMAS = (0.05, 0.10, 0.15, 0.20)
OUTPUT_FIELDS = (
    "id",
    "label",
    "tables",
    "sigma",
    "status",
    "job",
    "source_kind",
    "source_path",
    "fa_mae",
    "md_mae_mm2_s",
    "ad_mae_mm2_s",
    "rd_mae_mm2_s",
    "dti_roi_voxels",
    "dti_protocol_version",
    "noise_corr_expected",
    "noise_corr_alt",
    "dipy_version",
)


def _invalid(row_id: str, reason: str) -> ValueError:
    return ValueError(f"inventory_invalid {row_id}: {reason}")


def load_inventory(path: Path) -> Dict[str, Any]:
    """Load and validate the row inventory; raise ValueError on any contract violation."""
    with open(path, "r", encoding="utf-8") as fh:
        inv = yaml.safe_load(fh)
    ref = inv.get("reference") or {}
    for key in ("nii", "bmatrix", "bvalue", "crop", "nb0", "n_dwi", "roi_voxels"):
        if key not in ref:
            raise _invalid("reference", f"missing {key}")
    if len(ref["crop"]) != 3:
        raise _invalid("reference", f"crop must have 3 entries, got {ref['crop']}")
    rows = inv.get("rows") or []
    seen: set = set()
    for row in rows:
        rid = row.get("id")
        if not rid or rid in seen:
            raise _invalid(str(rid), "missing or duplicate id")
        seen.add(rid)
        if row.get("status") not in STATUSES:
            raise _invalid(rid, f"status {row.get('status')!r} not in {STATUSES}")
        tables = row.get("tables") or []
        if not tables or any(t not in DTI_TABLES for t in tables):
            raise _invalid(
                rid, f"tables {tables} must be a non-empty subset of {DTI_TABLES}"
            )
        sigma = row.get("sigma")
        if sigma is None or not any(math.isclose(sigma, s) for s in PAPER_SIGMAS):
            raise _invalid(rid, f"sigma {sigma} not in {PAPER_SIGMAS}")
        if not row.get("job"):
            raise _invalid(rid, "missing job")
        if row["status"] == "ready":
            src = row.get("source") or {}
            if src.get("kind") not in SOURCE_KINDS or not src.get("path"):
                raise _invalid(
                    rid, f"ready rows need source.kind in {SOURCE_KINDS} and a path"
                )
    return inv


@dataclass
class Reference:
    """Clean D-Brain reference on the paper crop, plus the full FOV for noise checks."""

    gt_fov01: np.ndarray  # (X, Y, Z_full, V) normalized, all channels
    gt_full01: np.ndarray  # (tx, ty, tz, nb0 + G) normalized crop
    gt_phys_b0: np.ndarray  # (tx, ty, tz, nb0) physical
    norm_params: np.ndarray  # (nb0 + G, 2)
    bvals: np.ndarray
    bvecs: np.ndarray
    nb0: int
    crop: Sequence[int]
    roi_threshold: float
    n_roi: int


def load_reference(ref_cfg: Dict[str, Any], root: Path) -> Reference:
    """Normalize exactly like ``DBrainDataLoader.load_data`` (per volume, full FOV)."""
    nb0, n_dwi = int(ref_cfg["nb0"]), int(ref_cfg["n_dwi"])
    take = nb0 + n_dwi
    tx, ty, tz = (int(c) for c in ref_cfg["crop"])
    raw = np.asarray(nib.load(str(root / ref_cfg["nii"])).dataobj, dtype=np.float64)
    gt_fov01, params = normalize_spatial_dimensions_with_params(raw)
    del raw
    gc.collect()
    norm_params = np.asarray(params[:take], dtype=np.float64)
    gt_full01 = np.ascontiguousarray(gt_fov01[:tx, :ty, :tz, :take])
    gtab = DBrainDataLoader(
        nii_path="__unused__",
        bvecs_path=str(root / ref_cfg["bmatrix"]),
        bvalue=float(ref_cfg["bvalue"]),
    ).load_gradient_table()
    roi_threshold = float(ref_cfg.get("roi_threshold", 0.02))
    n_roi = int(compute_roi_mask(gt_full01[..., nb0:], roi_threshold).sum())
    if n_roi != int(ref_cfg["roi_voxels"]):
        raise ValueError(
            f"reference_roi_mismatch loaded={n_roi} inventory={ref_cfg['roi_voxels']}"
        )
    return Reference(
        gt_fov01=gt_fov01,
        gt_full01=gt_full01,
        gt_phys_b0=invert_normalization(gt_full01[..., :nb0], norm_params[:nb0]),
        norm_params=norm_params,
        bvals=np.asarray(gtab.bvals, dtype=np.float64)[:take],
        bvecs=np.asarray(gtab.bvecs, dtype=np.float64)[:take],
        nb0=nb0,
        crop=(tx, ty, tz),
        roi_threshold=roi_threshold,
        n_roi=n_roi,
    )


def array_dwi_native01(path: Path, ref: Reference) -> np.ndarray:
    """Physical ``[b0s, DWIs]`` export -> normalized native DWIs on the paper crop."""
    vol = np.load(path)
    if vol.shape != ref.gt_full01.shape:
        raise ValueError(f"export_shape_mismatch {vol.shape} != {ref.gt_full01.shape}")
    if not np.allclose(vol[..., : ref.nb0], ref.gt_phys_b0, rtol=1e-5, atol=1e-3):
        raise ValueError(f"export_b0_not_clean_gt {path}")
    return apply_normalization(vol, ref.norm_params)[..., ref.nb0 :]


def recompute_array_row(
    row: Dict[str, Any], ref: Reference, ref_cfg: Dict[str, Any], root: Path
) -> Dict[str, Any]:
    dwi01 = array_dwi_native01(root / row["source"]["path"], ref)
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
    if not noise["noise_realization_ok"]:
        raise ValueError(
            f"noise_realization_mismatch {row['id']}: "
            f"corr(seed {noise['noise_seed_expected']})={noise['noise_corr_expected']:.4f} "
            f"<= corr(seed {noise['noise_seed_alt']})={noise['noise_corr_alt']:.4f} + margin"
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
    return {**dti, **noise}


def read_run_metrics_row(
    row: Dict[str, Any], ref_cfg: Dict[str, Any], root: Path
) -> Dict[str, Any]:
    path = root / row["source"]["path"]
    with open(path, "r", encoding="utf-8") as fh:
        dti = json.load(fh)
    version = dti.get("dti_protocol_version")
    if version != DTI_PROTOCOL_VERSION:
        raise ValueError(
            f"run_metrics_not_canonical {row['id']}: dti_protocol_version={version!r}"
        )
    if dti.get("dti_roi") != "omega_roi_eval" or dti.get("dti_roi_voxels") != int(
        ref_cfg["roi_voxels"]
    ):
        raise ValueError(
            f"run_metrics_roi_mismatch {row['id']}: roi={dti.get('dti_roi')} "
            f"voxels={dti.get('dti_roi_voxels')} expected={ref_cfg['roi_voxels']}"
        )
    manifest = path.with_name("run_manifest.json")
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        seed = payload.get("seed")
        if seed is not None and int(seed) != int(ref_cfg["noise_seed"]):
            raise ValueError(
                f"run_metrics_seed_mismatch {row['id']}: seed={seed} "
                f"expected={ref_cfg['noise_seed']}"
            )
        config = payload.get("config") or {}
        if is_stale_sequential(
            config.get("sampling_mode"), config.get("window_policy")
        ):
            raise ValueError(f"run_metrics_stale_sequential {row['id']}")
    return dti


def _output_row(
    row: Dict[str, Any], metrics: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    src = row.get("source") or {}
    m = metrics or {}
    return {
        "id": row["id"],
        "label": row["label"],
        "tables": ";".join(row["tables"]),
        "sigma": float(row["sigma"]),
        "status": row["status"],
        "job": row["job"],
        "source_kind": src.get("kind"),
        "source_path": src.get("path"),
        "fa_mae": m.get("fa_mae"),
        "md_mae_mm2_s": m.get("md_mae"),
        "ad_mae_mm2_s": m.get("ad_mae"),
        "rd_mae_mm2_s": m.get("rd_mae"),
        "dti_roi_voxels": m.get("dti_roi_voxels"),
        "dti_protocol_version": m.get("dti_protocol_version"),
        "noise_corr_expected": m.get("noise_corr_expected"),
        "noise_corr_alt": m.get("noise_corr_alt"),
        "dipy_version": dipy.__version__,
    }


def build_rows(
    inv: Dict[str, Any], root: Path, *, row_ids: Optional[Sequence[str]] = None
) -> List[Dict[str, Any]]:
    """Compute ready rows (raising on invalid sources) and pass pending rows through."""
    ref_cfg = inv["reference"]
    rows = [r for r in inv["rows"] if row_ids is None or r["id"] in set(row_ids)]
    needs_ref = any(
        r["status"] == "ready" and r["source"]["kind"] == "array" for r in rows
    )
    ref = load_reference(ref_cfg, root) if needs_ref else None
    out = []
    for row in rows:
        metrics = None
        if row["status"] == "ready":
            if row["source"]["kind"] == "array":
                metrics = recompute_array_row(row, ref, ref_cfg, root)
            else:
                metrics = read_run_metrics_row(row, ref_cfg, root)
            logging.info(
                "%s: FA-MAE %.4f MD-MAE %.3e mm^2/s",
                row["id"],
                metrics["fa_mae"],
                metrics["md_mae"],
            )
        out.append(_output_row(row, metrics))
    return out


def write_outputs(rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dbrain_dti_rows.csv"
    json_path = out_dir / "dbrain_dti_rows.json"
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
    inv = load_inventory(inv_path)
    row_ids = [r.strip() for r in args.rows.split(",")] if args.rows else None
    rows = build_rows(inv, root, row_ids=row_ids)
    paths = write_outputs(rows, args.out_dir)
    summary = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    print(json.dumps({"rows": len(rows), "by_status": summary, **paths}, indent=2))


if __name__ == "__main__":
    main()
