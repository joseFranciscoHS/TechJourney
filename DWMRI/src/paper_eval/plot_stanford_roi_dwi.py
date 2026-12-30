"""Triplanar noisy-vs-denoised DWI zooms on the frozen Stanford fixel ROIs.

Same 3 regions x 3 planes layout as ``plot_fixels.plot_region_triplanar``,
but zoomed panels are one representative DWI volume (not fixel glyphs, not
b0, not a mean). Locator is the noisy DWI of that same volume with the red
10x10 box. Writes ``stanford_dwi_{name}.png`` so fixel PNGs stay as reference.
"""

from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from paper_eval.plot_dbrain_qualitative import map_limits
from paper_eval.plot_fixels import (
    ARM_LABELS,
    DEFAULT_ARMS,
    REGION_LABELS,
    TRIPLANAR_PLANES,
    display_roi,
    full_slice,
    load_rois,
    plane_roi,
    plot_locator_panel,
    roi_slice,
    roi_to_cube,
)
from paper_eval.wm_mask import load_shared_brain_mask

B0_BVAL_THR = 50.0
DWI_BVAL_THR = 100.0
CLIM_PERCENTILES = (1.0, 99.0)
FIG_PREFIX = "stanford_dwi"


def dwi_figure_filename(name: str) -> str:
    """Paper/study PNG name that does not collide with fixel figures."""
    return f"{FIG_PREFIX}_{name}.png"


def pick_dwi_index(bvals: np.ndarray, vol_index: Optional[int] = None) -> int:
    """Mid DWI with b>100, or an explicit index that is not a b0."""
    bvals = np.asarray(bvals, dtype=np.float64).ravel()
    if vol_index is not None:
        idx = int(vol_index)
        if idx < 0 or idx >= bvals.size:
            raise ValueError(f"--vol-index {idx} out of range for {bvals.size} volumes")
        if float(bvals[idx]) < B0_BVAL_THR:
            raise ValueError(
                f"volume {idx} is a b0 (b={float(bvals[idx]):.1f}), not a DWI"
            )
        return idx
    dw = np.where(bvals > DWI_BVAL_THR)[0]
    if dw.size == 0:
        raise ValueError("no DWI volumes with b>100 in bvals")
    return int(dw[len(dw) // 2])


def shared_clim(
    vol_3d: np.ndarray,
    percentiles: Tuple[float, float] = CLIM_PERCENTILES,
) -> Tuple[float, float]:
    """1st–99th percentile clim from a noisy 3D DWI volume."""
    finite = np.asarray(vol_3d, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, list(percentiles))
    return float(lo), max(float(hi), float(lo) + 1e-6)


def load_arm_dwi_volume(arrays_root: str, arm: str) -> np.ndarray:
    path = os.path.join(arrays_root, arm, f"denoised_{arm}.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing denoised volume for arm '{arm}': {path}")
    return np.load(path)


def plot_dwi_zoom_panel(
    ax,
    slice_2d: np.ndarray,
    vmin: float,
    vmax: float,
    title: Optional[str] = None,
    title_fontsize: float = 13,
) -> None:
    """10x10 grayscale zoom; same ``.T`` / ``origin=lower`` as glyph panels."""
    h, w = slice_2d.shape
    ax.imshow(
        slice_2d.T,
        cmap="gray",
        origin="lower",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlim(-0.5, h - 0.5)
    ax.set_ylim(-0.5, w - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=title_fontsize, rotation=35, ha="left", pad=2)


def plot_region_triplanar_dwi(
    roi: Dict[str, Any],
    arms: Sequence[str],
    vols_by_arm: Dict[str, np.ndarray],
    locator_vol: np.ndarray,
    out_path: str,
    vmin: float,
    vmax: float,
    locator_title: str = "noisy DWI",
    panel_size: float = 3.8,
    dpi: int = 250,
) -> str:
    """One region: 3 orthogonal faces of a 10^3 cube x locator + DWI zooms."""
    shape = locator_vol.shape[:3]
    cube = roi_to_cube(roi, shape)
    region = str(roi.get("name", "region"))
    n_rows = len(TRIPLANAR_PLANES)
    n_zoom_cols = len(arms)
    n_cols = 1 + n_zoom_cols
    locator_ratio = 1.8
    fig = plt.figure(
        figsize=(panel_size * (locator_ratio + n_zoom_cols), panel_size * n_rows)
    )
    gs = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        width_ratios=[locator_ratio] + [1.0] * n_zoom_cols,
        wspace=0.06,
        hspace=0.14,
    )
    for r, (axis, plane_name) in enumerate(TRIPLANAR_PLANES):
        prow = plane_roi(cube, axis, name=plane_name)
        ax_loc = fig.add_subplot(gs[r, 0])
        plot_locator_panel(
            ax_loc,
            full_slice(locator_vol, prow),
            prow,
            title=locator_title if r == 0 else None,
            title_fontsize=13,
            vmin=vmin,
            vmax=vmax,
        )
        ax_loc.set_ylabel(f"{region}\n{plane_name}", fontsize=12)
        for c, arm in enumerate(arms):
            ax = fig.add_subplot(gs[r, 1 + c])
            if arm not in vols_by_arm:
                ax.axis("off")
                continue
            zoom = roi_slice(vols_by_arm[arm], prow)
            plot_dwi_zoom_panel(
                ax,
                zoom,
                vmin=vmin,
                vmax=vmax,
                title=arm if r == 0 else None,
            )
    fig.suptitle(region.replace("_", " "), fontsize=14, y=0.995)
    fig.subplots_adjust(
        left=0.06, right=0.995, top=0.93, bottom=0.03, wspace=0.06, hspace=0.14
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved triplanar DWI figure: %s", out_path)
    return out_path


CONSOLIDATED_DWI_FIG = "stanford_dwi_consolidated.png"


def plot_consolidated_dwi(
    rois: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    vols_by_arm: Dict[str, np.ndarray],
    locator_vol: np.ndarray,
    out_path: str,
    vmin: float,
    vmax: float,
    *,
    dpi: int = 250,
) -> str:
    """One paper figure: three ROIs, wider DWI crops, readable method names."""
    n_cols = 1 + len(arms)
    fig = plt.figure(figsize=(10.8, 4.85))
    gs = GridSpec(
        len(rois),
        n_cols,
        figure=fig,
        width_ratios=[1.35] + [1.0] * len(arms),
        hspace=0.18,
        wspace=0.08,
    )
    shape = locator_vol.shape[:3]
    for r, roi in enumerate(rois):
        shown = display_roi(roi, shape)
        ax_loc = fig.add_subplot(gs[r, 0])
        plot_locator_panel(
            ax_loc,
            full_slice(locator_vol, shown),
            shown,
            title="Noisy DWI" if r == 0 else None,
            title_fontsize=11,
            vmin=vmin,
            vmax=vmax,
        )
        ax_loc.set_ylabel(
            REGION_LABELS.get(str(roi.get("name")), str(roi.get("name"))),
            fontsize=11,
        )
        for c, arm in enumerate(arms):
            ax = fig.add_subplot(gs[r, 1 + c])
            plot_dwi_zoom_panel(
                ax,
                roi_slice(vols_by_arm[arm], shown),
                vmin=vmin,
                vmax=vmax,
                title=ARM_LABELS.get(arm, arm) if r == 0 else None,
                title_fontsize=10,
            )
    fig.subplots_adjust(
        left=0.055, right=0.995, top=0.80, bottom=0.04, wspace=0.08, hspace=0.22
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved consolidated DWI figure: %s", out_path)
    return out_path


def main(argv: Optional[list[str]] = None) -> None:
    """CLI: triplanar per-region noisy-vs-denoised DWI zooms."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Plot Stanford ROI DWI zooms (noisy vs denoisers)"
    )
    parser.add_argument("--study-root", default=None)
    parser.add_argument(
        "--rois",
        default=None,
        help="Path to stanford_fixel_rois.yaml (default: beside plot_fixels.py)",
    )
    parser.add_argument("--arms", default=DEFAULT_ARMS)
    parser.add_argument(
        "--paper-dir",
        default=None,
        help="Directory for paper PNGs (default: paper/figures)",
    )
    parser.add_argument(
        "--vol-index",
        type=int,
        default=None,
        help="Explicit DWI volume index (must not be a b0). "
        "Default: mid volume with b>100.",
    )
    args = parser.parse_args(argv)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    study_root = args.study_root or os.path.join(
        repo_root, "tmp", "paper_final_k16_stanford_fixels"
    )
    rois_path = args.rois or os.path.join(script_dir, "stanford_fixel_rois.yaml")
    paper_dir = args.paper_dir or os.path.join(repo_root, "paper", "figures")
    fig_dir = os.path.join(study_root, "figures")
    arrays_root = os.path.join(study_root, "arrays")

    rois = load_rois(rois_path)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    noisy_dir = os.path.join(arrays_root, "noisy")
    bvals_path = os.path.join(noisy_dir, "bvals")
    if not os.path.isfile(bvals_path):
        raise SystemExit(f"Missing noisy bvals: {bvals_path}")
    bvals = np.loadtxt(bvals_path).ravel()
    vol_index = pick_dwi_index(bvals, args.vol_index)
    logging.info(
        "Using DWI volume index %d (b=%.1f)", vol_index, float(bvals[vol_index])
    )

    vols_by_arm: Dict[str, np.ndarray] = {}
    for arm in arms:
        try:
            vol4 = load_arm_dwi_volume(arrays_root, arm)
        except FileNotFoundError:
            logging.warning("Skipping missing DWI arm: %s", arm)
            continue
        vols_by_arm[arm] = vol4[..., vol_index]
    present = [a for a in arms if a in vols_by_arm]
    if not present:
        raise SystemExit(f"No DWI arms found under {arrays_root}")
    missing = [a for a in arms if a not in present]
    if missing:
        raise SystemExit(
            f"Refusing per-region paper figures; missing DWI arms: {missing}"
        )

    locator_vol = vols_by_arm["noisy"]
    mask = load_shared_brain_mask(study_root).astype(bool)
    vmin, vmax = map_limits(locator_vol, mask)
    logging.info("Shared noisy DWI clim inside brain: [%.4f, %.4f]", vmin, vmax)

    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(paper_dir, exist_ok=True)
    study_out = os.path.join(fig_dir, CONSOLIDATED_DWI_FIG)
    plot_consolidated_dwi(
        rois, present, vols_by_arm, locator_vol, study_out, vmin, vmax
    )
    paper_out = os.path.join(paper_dir, CONSOLIDATED_DWI_FIG)
    shutil.copy2(study_out, paper_out)
    logging.info("Copied consolidated DWI figure to %s", paper_out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
