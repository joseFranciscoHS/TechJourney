#!/usr/bin/env python3
"""Render D-Brain v2 qualitative panels from the exact main-table arms.

Run from DWMRI: ``uv run python -m paper_eval.plot_dbrain_qualitative``.
The inventory locates the phantom and local baselines. Place the two physical
Hybrid RGS exports and the native MD-S2S export from tier0b-l4-d13d under
``tmp/tier0b/edge_arrays/<row_id>/`` (override with ``--arrays``).
"""

import argparse
import gc
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from paper_eval.dbrain_dti_rows import (
    array_dwi_native01,
    load_inventory,
    load_reference,
)
from paper_eval.dbrain_image_rows import (
    load_arm_dwi01,
    load_image_inventory,
    noisy_dwi01,
)
from paper_eval.dti_metrics import assemble_canonical_dti_stack, compute_dti_maps
from paper_eval.paper_tables import MAIN_IDS, ROOT, TABLE, load_table
from paper_eval.tier0b_gates import ROI_VOXELS
from utils.eval_protocol import compute_roi_mask

OUT = ROOT / "paper/figures"


def map_limits(ref, mask, *, error_of=None):
    """Display range from inside the brain only."""
    if error_of is None:
        return tuple(np.percentile(ref[mask], (1, 99)))
    return 0.0, float(np.percentile(np.abs(error_of - ref)[mask], 98))


ARRAYS = Path("tmp/tier0b/edge_arrays")
LABELS = (
    "Noisy input",
    "MP-PCA",
    "Patch2Self",
    "MD-S2S",
    "DRCNet",
    "Restormer",
)
LOGGER = logging.getLogger(__name__)


def per_gradient_roi(gt_full01, *, nb0, threshold):
    """Canonical ROI uses the normalized DWI reference, not the physical stack or b0s."""
    return compute_roi_mask(gt_full01[..., nb0:], threshold)


def check_arm(row_id, dwi01, gt01, roi, table):
    """Return per-direction clipped ROI MSE only if pooled PSNR matches the CSV."""
    count = int(roi.sum())
    if count != ROI_VOXELS or dwi01.shape != gt01.shape or roi.shape != gt01.shape[:-1]:
        raise ValueError(f"figure_arm_mismatch {row_id}: shape or ROI ({count} voxels)")
    # Reduce directions separately to bound working memory.
    errors = []
    for grad in range(gt01.shape[-1]):
        data = np.asarray(dwi01[..., grad])
        if not np.isfinite(data).all():
            raise ValueError(f"figure_arm_mismatch {row_id}: non-finite output")
        resid = np.clip(data[roi], 0, 1) - gt01[..., grad][roi]
        errors.append(np.mean(resid**2, dtype=np.float64))
    expected = float(table[row_id]["psnr_roi"])
    pooled = float(np.mean(errors))
    peak = float(gt01[roi].max()) if pooled else 1.0
    score = 10 * np.log10(peak**2 / pooled) if pooled else np.inf
    if not np.isfinite(score) or abs(score - expected) > 1e-3:
        raise ValueError(
            f"figure_arm_mismatch {row_id}: expected {expected:.5f}, got {score:.5f}"
        )
    LOGGER.info("%s: PSNR-ROI %.5f dB (%d voxels)", row_id, score, count)
    return np.asarray(errors)


def _arm_volumes(root, arrays, table, ref, ref_cfg, image_rows):
    noisy = MAIN_IDS[0]
    yield (
        noisy,
        noisy_dwi01(
            ref,
            float(table[noisy]["sigma"]),
            seed=int(table[noisy]["noise_seed"]),
            noise_type=ref_cfg["noise_type"],
        ),
    )
    for row_id in MAIN_IDS[1:3]:
        yield row_id, load_arm_dwi01(image_rows[row_id], ref, root)
    row_id = MAIN_IDS[3]
    yield (
        row_id,
        np.load(arrays / row_id / "denoised_mds2s_native_xyzv.npy", mmap_mode="r"),
    )
    for row_id in MAIN_IDS[4:]:
        yield (
            row_id,
            array_dwi_native01(arrays / row_id / f"denoised_{row_id}.npy", ref),
        )


def _slice_maps(ref, dwi01, z):
    physical, _ = assemble_canonical_dti_stack(
        dwi01[:, :, z : z + 1],
        ref.gt_full01[:, :, z : z + 1],
        ref.norm_params,
        nb0=ref.nb0,
    )
    maps = compute_dti_maps(physical, ref.bvals, ref.bvecs)
    return {key: maps[key][..., 0] for key in ("fa", "md")}


def _panels(root, arrays, table, *, want_famd):
    image_inventory = load_image_inventory(root / "experiments/dbrain_image_rows.yaml")
    ref_cfg = load_inventory(root / image_inventory["reference_inventory"])["reference"]
    ref = load_reference(ref_cfg, root)
    roi = per_gradient_roi(ref.gt_full01, nb0=ref.nb0, threshold=ref.roi_threshold)
    gt = ref.gt_full01[..., ref.nb0 :]
    z, grad = gt.shape[2] // 2, gt.shape[3] // 2
    dwi = {"gt": gt[:, :, z, grad].copy()}
    tensor = {"gt": _slice_maps(ref, gt, z)} if want_famd else {}
    per_grad = {}
    for row_id, native in _arm_volumes(
        root,
        arrays,
        table,
        ref,
        ref_cfg,
        {row["id"]: row for row in image_inventory["rows"]},
    ):
        errors = check_arm(row_id, native, gt, roi, table)
        if want_famd:
            tensor[row_id] = _slice_maps(ref, native, z)
        peak = float(gt.max())
        with np.errstate(divide="ignore"):
            per_grad[row_id] = 10 * np.log10(peak**2 / errors)
        if not np.isfinite(per_grad[row_id]).all():
            raise ValueError(f"invalid_per_gradient_psnr {row_id}")
        dwi[row_id] = np.clip(native[:, :, z, grad], 0, 1)
        # The full-FOV reference is no longer needed after drawing the noisy arm.
        if row_id == MAIN_IDS[0]:
            del ref.gt_fov01
            gc.collect()
        del native
    return dwi, tensor, per_grad


def _figure_grid(row_names, column_names):
    fig, axes = plt.subplots(
        len(row_names),
        len(column_names),
        figsize=(7.4, 4.8),
        squeeze=False,
        layout="constrained",
    )
    for j, title in enumerate(column_names):
        axes[0, j].set_title(title, fontsize=9)
    for i, label in enumerate(row_names):
        axes[i, 0].set_ylabel(label, fontsize=9)
        for ax in axes[i]:
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    return fig, axes


def plot_qualitative(out, slices, mask):
    ref = slices["gt"]
    h, w = ref.shape
    cy, cx = h // 2, int(w * 0.42)
    rh, rw = h // 7, w // 7
    zoom = (slice(cy - rh, cy + rh), slice(cx - rw, cx + rw))
    lo, hi = map_limits(ref, mask)
    emax = map_limits(ref, mask, error_of=slices[MAIN_IDS[0]])[1]
    fig, axes = _figure_grid(("DWI", "Zoom", "|Error|"), (*LABELS, "Clean reference"))
    for j, key in enumerate((*MAIN_IDS, "gt")):
        image = np.array(slices[key], copy=True)
        image[~mask] = np.nan
        axes[0, j].imshow(np.rot90(image), cmap="gray", vmin=lo, vmax=hi)
        axes[1, j].imshow(np.rot90(image[zoom]), cmap="gray", vmin=lo, vmax=hi)
        err = np.abs(slices[key] - ref)
        err[~mask] = np.nan
        error = axes[2, j].imshow(np.rot90(err), cmap="magma", vmin=0, vmax=emax)
    fig.colorbar(error, ax=list(axes[2]), shrink=0.8, label="Normalized intensity")
    fig.savefig(out / "dbrain_qualitative_main.png", dpi=250)
    plt.close(fig)


def plot_famd(out, maps):
    fig, axes = _figure_grid(
        ("FA", "|FA error|", "MD", "|MD error|"), ("Clean reference", *LABELS)
    )
    for offset, metric, scale in ((0, "fa", 1), (2, "md", 1e5)):
        ref = maps["gt"][metric] * scale
        mask = np.isfinite(ref) & (maps["gt"]["fa"] > 0)
        err_max = map_limits(ref, mask, error_of=maps[MAIN_IDS[0]][metric] * scale)[1]
        lo, hi = (0, 0.8) if metric == "fa" else map_limits(ref, mask)
        for j, key in enumerate(("gt", *MAIN_IDS)):
            data = np.array(maps[key][metric] * scale, copy=True)
            data[~mask] = np.nan
            image = axes[offset, j].imshow(
                np.rot90(data), cmap="gray", vmin=lo, vmax=hi
            )
            err = np.abs(maps[key][metric] * scale - ref)
            err[~mask] = np.nan
            error = axes[offset + 1, j].imshow(
                np.rot90(err), cmap="magma", vmin=0, vmax=err_max
            )
        unit = "" if metric == "fa" else r"$10^{-5}$ mm$^2$/s"
        fig.colorbar(image, ax=list(axes[offset]), shrink=0.8, label=unit)
        fig.colorbar(error, ax=list(axes[offset + 1]), shrink=0.8, label=unit)
    fig.savefig(out / "dbrain_fa_md_preservation.png", dpi=250)
    plt.close(fig)


def plot_per_gradient(out, per_grad):
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    series = [per_grad[key] for key in MAIN_IDS]
    parts = ax.violinplot(series, showmeans=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_alpha(0.55)
    ax.boxplot(series, widths=0.16, showfliers=False)
    ax.set_xticks(range(1, len(LABELS) + 1), LABELS, rotation=20, ha="right")
    ax.set_ylabel("Per-gradient PSNR-ROI (dB)")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(out / "dbrain_per_gradient_psnr.png", dpi=250)
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--arrays",
        type=Path,
        default=ARRAYS,
        help="Artifact directory relative to --root.",
    )
    parser.add_argument("--csv", type=Path, default=TABLE.relative_to(ROOT))
    parser.add_argument("--out", type=Path, default=OUT.relative_to(ROOT))
    parser.add_argument(
        "--require-hybrids", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--skip-famd", action="store_true")
    parser.add_argument("--skip-per-gradient", action="store_true")
    args = parser.parse_args()
    root = args.root
    table = load_table(root / args.csv)
    dwi, famd, series = _panels(
        root,
        root / args.arrays,
        table,
        want_famd=not args.skip_famd,
    )
    image_inventory = load_image_inventory(root / "experiments/dbrain_image_rows.yaml")
    ref_cfg = load_inventory(root / image_inventory["reference_inventory"])["reference"]
    ref = load_reference(ref_cfg, root)
    mask = per_gradient_roi(ref.gt_full01, nb0=ref.nb0, threshold=ref.roi_threshold)[
        :, :, ref.gt_full01.shape[2] // 2
    ]
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        staging = Path(folder)
        plot_qualitative(staging, dwi, mask)
        if not args.skip_famd:
            plot_famd(staging, famd)
        if not args.skip_per_gradient:
            plot_per_gradient(staging, series)
        for file in staging.iterdir():
            file.replace(out / file.name)
            LOGGER.info("Wrote %s", out / file.name)


if __name__ == "__main__":
    main()
