"""Matplotlib glyph panels for the Stanford CSD fixel figure (locator + arms).

A "glyph" here is a set of short line segments per voxel, one per detected
CSD peak, oriented along the in-plane component of `peak_dirs` and colored/
scaled by `peak_values`. This mirrors the qualitative fixel-glyph panels in
LNNN Figs. 10-11 (Aguayo-Gonzalez et al., Front. Neuroinform. 2024) without
reimplementing their pipeline — see plan "Summary".

Paper figures are one PNG per WM region: 3 planes (xy/xz/yz of a 10^3 cube)
x locator + five volumetric arms. YAML ROIs remain 2D boxes; `roi_to_cube`
expands the slice axis to 10 voxels centered on `index`. Locator contrast is
noisy DTI FA; glyphs are omitted outside the shared FA>0.3 WM mask.

ROI convention (`stanford_fixel_rois.yaml` schema):
    name: corona_radiata_crossing
    axis: 2            # 0=x (sagittal), 1=y (coronal), 2=z (axial)
    index: 40          # slice index along `axis`
    bbox: [[x0, x1], [y0, y1]]   # bbox in the two remaining axes, ascending
                                  # order (e.g. axis=2 -> bbox is [x-range, y-range])
    description: free-text rationale from the scout pass
"""

import logging
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PEAK_VALUE_EPS = 1e-8
DEFAULT_ARMS = (
    "noisy,mppca,p2s,drcnet3d,restormer3d,restormer3d_large,res_cnn_2d,restormer2d"
)
TRIPLANAR_ARMS = "noisy,mppca,drcnet3d,restormer3d,restormer3d_large"
PAPER_FIG_NAME = "stanford_fixel_glyphs.png"
CONSOLIDATED_FIXEL_FIG = "stanford_fixels_consolidated.png"
TRIPLANAR_PLANES = ((2, "xy"), (1, "xz"), (0, "yz"))
CUBE_SIZE = 10
# TODO: tech debt — 24-voxel display crop is a readability choice; frozen YAML boxes stay 10x10.
DISPLAY_SIZE = 24
ARM_LABELS = {
    "noisy": "Noisy",
    "mppca": "MP-PCA",
    "p2s": "Patch2Self",
    "drcnet3d": "DRCNet",
    "restormer3d": "Restormer",
    "restormer3d_large": "Restormer-large",
    "res_cnn_2d": "Res-CNN-2D",
    "restormer2d": "Restormer-2D",
}
REGION_LABELS = {
    "callosal_crossing": "Callosal crossing",
    "corona_radiata_crossing": "Corona radiata",
    "gyral_blade": "Gyral blade",
}


def load_rois(yaml_path: str) -> List[Dict[str, Any]]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    rois = payload.get("rois", [])
    for roi in rois:
        if "axis" not in roi or "index" not in roi or "bbox" not in roi:
            raise ValueError(f"ROI entry missing axis/index/bbox: {roi}")
    return rois


def _other_axes(axis: int) -> Sequence[int]:
    return tuple(a for a in (0, 1, 2) if a != axis)


def _centered_window(center: int, size: int, length: int) -> Tuple[int, int]:
    """Half-open [lo, hi) of length `size` centered on `center`, clamped to volume."""
    if size > length:
        raise ValueError(f"window size {size} exceeds axis length {length}")
    lo = int(center) - size // 2
    hi = lo + size
    if lo < 0:
        lo, hi = 0, size
    if hi > length:
        hi = length
        lo = hi - size
    return lo, hi


def display_roi(
    roi: Dict[str, Any],
    vol_shape: Sequence[int],
    size: int = DISPLAY_SIZE,
) -> Dict[str, Any]:
    """Widen a frozen 10x10 ROI to a readable display crop, same center."""
    axis = int(roi["axis"])
    other = _other_axes(axis)
    (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
    c0 = (int(b0lo) + int(b0hi)) // 2
    c1 = (int(b1lo) + int(b1hi)) // 2
    out = dict(roi)
    out["bbox"] = [
        list(_centered_window(c0, size, int(vol_shape[other[0]]))),
        list(_centered_window(c1, size, int(vol_shape[other[1]]))),
    ]
    return out


def roi_to_cube(
    roi: Dict[str, Any],
    vol_shape: Sequence[int],
    size: int = CUBE_SIZE,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Expand a 2D YAML ROI to a 10^3 cube: keep in-plane bbox, center `size` on `index`."""
    axis = int(roi["axis"])
    (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
    other = _other_axes(axis)
    cube = [(0, 0), (0, 0), (0, 0)]
    cube[axis] = _centered_window(int(roi["index"]), size, int(vol_shape[axis]))
    cube[other[0]] = (int(b0lo), int(b0hi))
    cube[other[1]] = (int(b1lo), int(b1hi))
    return cube[0], cube[1], cube[2]


def plane_roi(
    cube: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    axis: int,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """2D ROI for one face of `cube`: mid-slice along `axis`, bbox = other extents."""
    lo, hi = cube[axis]
    other = _other_axes(axis)
    return {
        "name": name,
        "axis": int(axis),
        "index": (int(lo) + int(hi)) // 2,
        "bbox": [list(cube[other[0]]), list(cube[other[1]])],
    }


def roi_slice(vol: np.ndarray, roi: Dict[str, Any]) -> np.ndarray:
    """Extract the 2D (+ trailing dims) slice + bbox described by `roi`.

    Works for spatial-only volumes (X,Y,Z), (X,Y,Z,npeaks), and
    (X,Y,Z,npeaks,3) — any trailing dims after the first 3 spatial dims are
    preserved as-is.
    """
    axis = int(roi["axis"])
    idx = int(roi["index"])
    (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
    other = _other_axes(axis)

    sl = [slice(None)] * vol.ndim
    sl[axis] = idx
    sl[other[0]] = slice(b0lo, b0hi)
    sl[other[1]] = slice(b1lo, b1hi)
    return vol[tuple(sl)]


def full_slice(vol: np.ndarray, roi: Dict[str, Any]) -> np.ndarray:
    """Full in-plane slice at `roi.index` (no bbox crop); trailing dims kept."""
    axis = int(roi["axis"])
    idx = int(roi["index"])
    sl = [slice(None)] * vol.ndim
    sl[axis] = idx
    return vol[tuple(sl)]


def apply_wm_to_panel(
    background_2d: np.ndarray,
    peak_dirs_2d: np.ndarray,
    peak_values_2d: np.ndarray,
    wm_2d: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero background and peak values outside the WM mask (same 2D face)."""
    if wm_2d is None:
        return background_2d, peak_dirs_2d, peak_values_2d
    wm = np.asarray(wm_2d, dtype=bool)
    bg = np.where(wm, np.nan_to_num(background_2d, nan=0.0), 0.0)
    vals = np.array(peak_values_2d, copy=True)
    vals[~wm] = 0.0
    return bg, peak_dirs_2d, vals


def locator_rectangle_xywh(roi: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Rectangle (x, y, width, height) matching ``imshow(slice.T, origin='lower')``.

    `roi_slice` / `full_slice` keep the two remaining spatial axes in ascending
    order. After `.T`, plot-x is other[0] and plot-y is other[1], so bbox
    ``[[b0lo, b0hi], [b1lo, b1hi]]`` maps to a box whose lower-left is
    ``(b0lo - 0.5, b1lo - 0.5)`` (pixel centers sit on integer coordinates).
    """
    (b0lo, b0hi), (b1lo, b1hi) = roi["bbox"]
    return (
        float(b0lo) - 0.5,
        float(b1lo) - 0.5,
        float(b0hi - b0lo),
        float(b1hi - b1lo),
    )


def plot_glyph_panel(
    ax,
    background_2d: np.ndarray,
    peak_dirs_2d: np.ndarray,
    peak_values_2d: np.ndarray,
    axis: int,
    title: Optional[str] = None,
    max_peaks: int = 3,
    glyph_scale: float = 0.45,
    value_thr: float = PEAK_VALUE_EPS,
    cmap: str = "gray",
    linewidth: float = 1.2,
    title_fontsize: float = 9,
) -> None:
    """Draw one glyph panel: grayscale background + per-voxel peak line segments.

    `peak_dirs_2d` is (H, W, npeaks, 3); only the two in-plane components
    (i.e. the two axes orthogonal to `axis`) are used to draw each glyph.
    """
    other = _other_axes(axis)
    h, w = background_2d.shape
    ax.imshow(
        background_2d.T,
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
        vmin=0.0,
        vmax=max(float(np.nanmax(background_2d)), 1e-6),
    )
    n_peaks = min(max_peaks, peak_dirs_2d.shape[-2])
    for i in range(h):
        for j in range(w):
            for k in range(n_peaks):
                val = float(peak_values_2d[i, j, k])
                if val <= value_thr:
                    continue
                d = peak_dirs_2d[i, j, k]
                dx, dy = float(d[other[0]]), float(d[other[1]])
                norm = (dx**2 + dy**2) ** 0.5
                if norm <= value_thr:
                    continue
                dx, dy = dx / norm, dy / norm
                ax.plot(
                    [i - glyph_scale * dx, i + glyph_scale * dx],
                    [j - glyph_scale * dy, j + glyph_scale * dy],
                    color="red" if k == 0 else "cyan" if k == 1 else "yellow",
                    linewidth=linewidth,
                    solid_capstyle="round",
                )
    ax.set_xlim(-0.5, h - 0.5)
    ax.set_ylim(-0.5, w - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=title_fontsize, rotation=35, ha="left", pad=2)


def plot_locator_panel(
    ax,
    background_2d: np.ndarray,
    roi: Dict[str, Any],
    title: Optional[str] = None,
    cmap: str = "gray",
    title_fontsize: float = 9,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    """Full-slice FA/GFA with a red bbox; same `.T` / `origin=lower` as glyphs.

    ``vmin``/``vmax`` default to 0 / ``nanmax`` so existing fixel locators
    are unchanged. DWI companion figures pass a shared percentile clim.
    """
    h, w = background_2d.shape
    if vmax is None:
        vmax = max(float(np.nanmax(background_2d)), 1e-6)
    if vmin is None:
        vmin = 0.0
    ax.imshow(
        background_2d.T,
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
        vmin=float(vmin),
        vmax=float(vmax),
    )
    x, y, width, height = locator_rectangle_xywh(roi)
    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            height,
            fill=False,
            edgecolor="red",
            linewidth=1.6,
        )
    )
    ax.set_xlim(-0.5, h - 0.5)
    ax.set_ylim(-0.5, w - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=title_fontsize)


def plot_fixel_figure(
    rois: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    peaks_by_arm: Dict[str, Dict[str, np.ndarray]],
    background_by_arm: Dict[str, np.ndarray],
    out_path: str,
    max_peaks: int = 3,
    glyph_scale: float = 0.45,
    panel_size: float = 2.2,
    locator_vol: Optional[np.ndarray] = None,
    locator_title: str = "noisy FA",
    glyph_linewidth: float = 1.2,
    wm_mask: Optional[np.ndarray] = None,
) -> str:
    """Build locator + arms x ROIs glyph grid and save it to `out_path`.

    Args:
        rois: list of ROI dicts (see module docstring / `load_rois`).
        arms: column order, e.g. ["noisy", "mppca", "p2s", "drcnet3d", ...].
        peaks_by_arm: `{arm: {"peak_dirs": ..., "peak_values": ...}}` — full
            (X, Y, Z, ...) arrays, same crop/shape for every arm.
        background_by_arm: `{arm: gfa_or_b0_volume}` — (X, Y, Z) background
            for each arm (typically CSD GFA on that arm's own denoised input).
        locator_vol: optional (X, Y, Z) noisy FA for column 0.
        wm_mask: optional (X, Y, Z) bool WM mask; glyphs outside it are omitted.
    """
    n_rows = len(rois)
    n_glyph_cols = len(arms)
    n_cols = n_glyph_cols + (1 if locator_vol is not None else 0)
    locator_ratio = 2.0
    width_ratios = (
        [locator_ratio] + [1.0] * n_glyph_cols
        if locator_vol is not None
        else [1.0] * n_glyph_cols
    )
    fig_w = panel_size * (
        (locator_ratio + n_glyph_cols) if locator_vol is not None else n_glyph_cols
    )
    fig = plt.figure(figsize=(fig_w, panel_size * n_rows))
    gs = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        width_ratios=width_ratios,
        wspace=0.08,
        hspace=0.18,
    )
    for r, roi in enumerate(rois):
        col0 = 0
        if locator_vol is not None:
            ax = fig.add_subplot(gs[r, 0])
            bg_full = full_slice(locator_vol, roi)
            loc_title = locator_title if r == 0 else None
            plot_locator_panel(ax, bg_full, roi, title=loc_title)
            ax.set_ylabel(roi.get("name", f"roi_{r}"), fontsize=8)
            col0 = 1
        for c, arm in enumerate(arms):
            ax = fig.add_subplot(gs[r, col0 + c])
            if arm not in peaks_by_arm or arm not in background_by_arm:
                ax.axis("off")
                continue
            bg_2d = roi_slice(background_by_arm[arm], roi)
            dirs_2d = roi_slice(peaks_by_arm[arm]["peak_dirs"], roi)
            vals_2d = roi_slice(peaks_by_arm[arm]["peak_values"], roi)
            wm_2d = roi_slice(wm_mask, roi) if wm_mask is not None else None
            bg_2d, dirs_2d, vals_2d = apply_wm_to_panel(bg_2d, dirs_2d, vals_2d, wm_2d)
            title = arm if r == 0 else None
            plot_glyph_panel(
                ax,
                bg_2d,
                dirs_2d,
                vals_2d,
                axis=int(roi["axis"]),
                title=title,
                max_peaks=max_peaks,
                glyph_scale=glyph_scale,
                linewidth=glyph_linewidth,
            )
            if locator_vol is None and c == 0:
                ax.set_ylabel(roi.get("name", f"roi_{r}"), fontsize=8)

    fig.subplots_adjust(
        left=0.07, right=0.995, top=0.92, bottom=0.04, wspace=0.08, hspace=0.18
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved fixel glyph figure: %s", out_path)
    return out_path


def plot_region_triplanar(
    roi: Dict[str, Any],
    arms: Sequence[str],
    peaks_by_arm: Dict[str, Dict[str, np.ndarray]],
    background_by_arm: Dict[str, np.ndarray],
    locator_vol: np.ndarray,
    out_path: str,
    locator_title: str = "noisy FA",
    max_peaks: int = 3,
    glyph_scale: float = 0.45,
    panel_size: float = 3.8,
    glyph_linewidth: float = 1.8,
    dpi: int = 250,
    wm_mask: Optional[np.ndarray] = None,
) -> str:
    """One region: 3 orthogonal faces of a 10^3 cube x locator + volumetric arms."""
    shape = locator_vol.shape[:3]
    cube = roi_to_cube(roi, shape)
    region = str(roi.get("name", "region"))
    n_rows = len(TRIPLANAR_PLANES)
    n_glyph_cols = len(arms)
    n_cols = 1 + n_glyph_cols
    locator_ratio = 1.8
    width_ratios = [locator_ratio] + [1.0] * n_glyph_cols
    fig = plt.figure(
        figsize=(panel_size * (locator_ratio + n_glyph_cols), panel_size * n_rows)
    )
    gs = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        width_ratios=width_ratios,
        wspace=0.06,
        hspace=0.14,
    )
    for r, (axis, plane_name) in enumerate(TRIPLANAR_PLANES):
        prow = plane_roi(cube, axis, name=plane_name)
        ax_loc = fig.add_subplot(gs[r, 0])
        loc_title = locator_title if r == 0 else None
        plot_locator_panel(
            ax_loc,
            full_slice(locator_vol, prow),
            prow,
            title=loc_title,
            title_fontsize=13,
        )
        ax_loc.set_ylabel(f"{region}\n{plane_name}", fontsize=12)
        for c, arm in enumerate(arms):
            ax = fig.add_subplot(gs[r, 1 + c])
            if arm not in peaks_by_arm or arm not in background_by_arm:
                ax.axis("off")
                continue
            bg_2d = roi_slice(background_by_arm[arm], prow)
            dirs_2d = roi_slice(peaks_by_arm[arm]["peak_dirs"], prow)
            vals_2d = roi_slice(peaks_by_arm[arm]["peak_values"], prow)
            wm_2d = roi_slice(wm_mask, prow) if wm_mask is not None else None
            bg_2d, dirs_2d, vals_2d = apply_wm_to_panel(bg_2d, dirs_2d, vals_2d, wm_2d)
            plot_glyph_panel(
                ax,
                bg_2d,
                dirs_2d,
                vals_2d,
                axis=axis,
                title=arm if r == 0 else None,
                max_peaks=max_peaks,
                glyph_scale=glyph_scale,
                linewidth=glyph_linewidth,
                title_fontsize=13,
            )
    fig.suptitle(region.replace("_", " "), fontsize=14, y=0.995)
    fig.subplots_adjust(
        left=0.06, right=0.995, top=0.93, bottom=0.03, wspace=0.06, hspace=0.14
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved triplanar fixel figure: %s", out_path)
    return out_path


def plot_consolidated_fixels(
    rois: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    peaks_by_arm: Dict[str, Dict[str, np.ndarray]],
    background_by_arm: Dict[str, np.ndarray],
    locator_vol: np.ndarray,
    out_path: str,
    *,
    locator_title: str = "Noisy FA",
    wm_mask: Optional[np.ndarray] = None,
    dpi: int = 250,
) -> str:
    """One paper figure: three ROIs, wider crops, readable names, peak-color legend."""
    n_cols = 1 + len(arms)
    fig = plt.figure(figsize=(10.8, 5.15))
    gs = GridSpec(
        len(rois),
        n_cols,
        figure=fig,
        width_ratios=[1.35] + [1.0] * len(arms),
        hspace=0.22,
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
            title=locator_title if r == 0 else None,
            title_fontsize=11,
        )
        ax_loc.set_ylabel(
            REGION_LABELS.get(str(roi.get("name")), str(roi.get("name"))),
            fontsize=11,
        )
        for c, arm in enumerate(arms):
            ax = fig.add_subplot(gs[r, 1 + c])
            bg_2d = roi_slice(background_by_arm[arm], shown)
            dirs_2d = roi_slice(peaks_by_arm[arm]["peak_dirs"], shown)
            vals_2d = roi_slice(peaks_by_arm[arm]["peak_values"], shown)
            mask_2d = roi_slice(wm_mask, shown) if wm_mask is not None else None
            bg_2d, dirs_2d, vals_2d = apply_wm_to_panel(
                bg_2d, dirs_2d, vals_2d, mask_2d
            )
            plot_glyph_panel(
                ax,
                bg_2d,
                dirs_2d,
                vals_2d,
                axis=int(shown["axis"]),
                title=ARM_LABELS.get(arm, arm) if r == 0 else None,
                title_fontsize=10,
                glyph_scale=0.52,
                linewidth=1.3,
            )
    fig.text(
        0.5,
        0.01,
        "Glyph color: red = first peak, cyan = second peak, yellow = third peak",
        ha="center",
        fontsize=11,
    )
    fig.subplots_adjust(
        left=0.055, right=0.995, top=0.80, bottom=0.07, wspace=0.08, hspace=0.28
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved consolidated fixel figure: %s", out_path)
    return out_path


def _load_locator_vol(
    study_root: str, locator_vol_path: Optional[str]
) -> Tuple[np.ndarray, str]:
    if locator_vol_path:
        if not os.path.isfile(locator_vol_path):
            raise FileNotFoundError(f"--locator-vol not found: {locator_vol_path}")
        return np.load(locator_vol_path), "locator"
    from paper_eval.scout_fixel_rois import load_locator_contrast

    return load_locator_contrast(study_root)


def main(argv=None) -> None:
    """CLI: triplanar per-region figures (default) or the legacy combined grid."""
    import argparse

    parser = argparse.ArgumentParser(description="Plot Stanford CSD fixel glyph figure")
    parser.add_argument("--study-root", default=None)
    parser.add_argument(
        "--rois",
        default=None,
        help="Path to stanford_fixel_rois.yaml (default: beside this module)",
    )
    parser.add_argument("--arms", default=TRIPLANAR_ARMS)
    parser.add_argument(
        "--out", default=None, help="Combined-grid PNG (with --combined)"
    )
    parser.add_argument(
        "--locator-vol",
        default=None,
        help="Optional (X,Y,Z) .npy for the locator column. "
        "Default: noisy DTI FA (dti/noisy/fa.npy).",
    )
    parser.add_argument(
        "--paper-dir",
        default=None,
        help="Directory for paper PNGs (default: paper/figures)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Write the legacy multi-ROI grid instead of per-region triplanar PNGs",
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

    rois = load_rois(rois_path)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    csd_root = os.path.join(study_root, "csd")

    peaks_by_arm = {}
    background_by_arm = {}
    for arm in arms:
        arm_dir = os.path.join(csd_root, arm)
        if not os.path.isdir(arm_dir):
            logging.warning("Skipping missing CSD arm: %s", arm)
            continue
        peaks_by_arm[arm] = {
            "peak_dirs": np.load(os.path.join(arm_dir, "peaks_dirs.npy")),
            "peak_values": np.load(os.path.join(arm_dir, "peaks_values.npy")),
        }
        gfa_path = os.path.join(arm_dir, "gfa.npy")
        if os.path.isfile(gfa_path):
            background_by_arm[arm] = np.load(gfa_path)
        else:
            background_by_arm[arm] = peaks_by_arm[arm]["peak_values"].max(axis=-1)

    present = [a for a in arms if a in peaks_by_arm]
    if not present:
        raise SystemExit(f"No CSD arms found under {csd_root}")
    missing = [a for a in arms if a not in present]
    if missing:
        logging.warning("Partial CSD grid; missing arms: %s", missing)

    locator_vol, locator_title = _load_locator_vol(study_root, args.locator_vol)
    wm_mask = None
    wm_path = os.path.join(study_root, "dti", "noisy", "wm_mask.npy")
    if os.path.isfile(wm_path):
        wm_mask = np.load(wm_path).astype(bool)
        logging.info(
            "Loaded WM mask for glyphs: %s (%d voxels)", wm_path, int(np.sum(wm_mask))
        )
    else:
        logging.warning("No WM mask at %s; glyphs are unmasked", wm_path)

    if args.combined:
        out_path = args.out or os.path.join(fig_dir, "fixel_glyphs.png")
        paper_out = os.path.join(paper_dir, PAPER_FIG_NAME)
        plot_fixel_figure(
            rois,
            present,
            peaks_by_arm,
            background_by_arm,
            out_path,
            locator_vol=locator_vol,
            locator_title=locator_title,
            wm_mask=wm_mask,
        )
        if present == arms:
            os.makedirs(paper_dir, exist_ok=True)
            shutil.copy2(out_path, paper_out)
            logging.info("Copied combined figure to %s", paper_out)
        else:
            logging.warning("Skipped paper combined copy (partial arm grid)")
        return

    if missing:
        raise SystemExit(
            f"Refusing per-region paper figures; missing CSD arms: {missing}"
        )
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(paper_dir, exist_ok=True)
    for roi in rois:
        name = str(roi.get("name", "region"))
        fname = f"stanford_fixels_{name}.png"
        study_out = os.path.join(fig_dir, fname)
        plot_region_triplanar(
            roi,
            present,
            peaks_by_arm,
            background_by_arm,
            locator_vol,
            study_out,
            locator_title=locator_title,
            wm_mask=wm_mask,
        )
        paper_out = os.path.join(paper_dir, fname)
        shutil.copy2(study_out, paper_out)
        logging.info("Copied triplanar figure to %s", paper_out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
