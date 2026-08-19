"""CPU scout for 10x10 white-matter boxes on the Stanford training crop.

Searches noisy CSD GFA (fallback: DTI FA) for high-anisotropy, low-CSF 10x10
windows on one axial, one coronal, and one sagittal slice. Writes locator
preview PNGs and prints candidate YAML. Coordinates are crop-space
(take_x=80, take_y=106, take_z=76), not native Stanford HARDI.

Do not use CSD mask.npy as a WM mask: it is b0 > 0.05 * max(b0) and keeps
ventricles. Air is excluded with a loose b0 floor; CSF is rejected via low
GFA/FA. DTI FA on this noisy crop is too sparse for 10x10 mean-FA windows.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from paper_eval.dti_metrics import compute_dti_maps
from paper_eval.plot_fixels import full_slice, plot_locator_panel

WINDOW = 10

# TODO: tech debt — FA_MEAN_MIN / GFA_MEAN_MIN / FA_CSF_MAX / MAX_CSF_FRAC /
# MIN_INSIDE_FRAC are unvalidated WM vs CSF heuristics on this Stanford crop.
# Noisy DTI FA is sparse (10x10 mean FA rarely reaches 0.4), so GFA from the
# existing noisy CSD is the primary inside-WM check; FA+b0 still reject CSF.
FA_MEAN_MIN = 0.12
GFA_MEAN_MIN = 0.50
FA_CSF_MAX = 0.15
MAX_CSF_FRAC = 0.20
MIN_INSIDE_FRAC = 0.80
B0_AIR_FRAC = 0.05
B0_BRIGHT_Q = 0.95
STRIDE = 1

# Named targets: mid-axial CC/crossing, mid-coronal corona radiata, sagittal
# gyral WM (peripheral, not ventricle). Ranges are inclusive slice indices and
# inclusive window-start limits on the two in-plane axes (other[0], other[1]).
ROI_SPECS: List[Dict[str, Any]] = [
    {
        "name": "callosal_crossing",
        "axis": 2,
        "index_lo": 36,
        "index_hi": 46,
        "b0_lo": 28,
        "b0_hi": 50,
        "b1_lo": 45,
        "b1_hi": 75,
        "prefer": "central",
        "description": (
            "mid-axial corpus callosum / crossing fibers on the training crop"
        ),
    },
    {
        "name": "corona_radiata_crossing",
        "axis": 1,
        "index_lo": 48,
        "index_hi": 62,
        "b0_lo": 50,
        "b0_hi": 64,
        "b0_lo_alt": 14,
        "b0_hi_alt": 28,
        "b1_lo": 40,
        "b1_hi": 68,
        "prefer": "superior",
        "description": (
            "mid-coronal corona radiata / CST crossing, lateral to midline "
            "and superior to ventricle"
        ),
    },
    {
        "name": "gyral_blade",
        "axis": 0,
        "index_lo": 16,
        "index_hi": 26,
        "index_lo_alt": 54,
        "index_hi_alt": 66,
        "b0_lo": 14,
        "b0_hi": 88,
        "b1_lo": 22,
        "b1_hi": 62,
        "prefer": "peripheral",
        "description": (
            "sagittal gyral WM blade (lateral high-GFA, not midline ventricle)"
        ),
    },
]


def _load_noisy_volume(
    arrays_root: str, arm: str = "noisy"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load denoised_<arm>.npy with .nii.gz fallback (plot_stanford_stage1 style)."""
    import nibabel as nib

    arm_dir = os.path.join(arrays_root, arm)
    npy = os.path.join(arm_dir, f"denoised_{arm}.npy")
    nii = os.path.join(arm_dir, f"denoised_{arm}.nii.gz")
    if os.path.isfile(npy):
        try:
            data = np.load(npy)
        except ValueError:
            if not os.path.isfile(nii):
                raise
            data = np.asanyarray(nib.load(nii).dataobj, dtype=np.float32)
    elif os.path.isfile(nii):
        data = np.asanyarray(nib.load(nii).dataobj, dtype=np.float32)
    else:
        raise FileNotFoundError(f"Missing noisy volume: {npy} or {nii}")
    bvals = np.loadtxt(os.path.join(arm_dir, "bvals")).ravel()
    bvecs = np.loadtxt(os.path.join(arm_dir, "bvecs"))
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    return np.asarray(data), bvals, bvecs


def load_locator_contrast(
    study_root: str,
    cache_path: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Return noisy CSD GFA for locators, else DTI FA.

    DTI FA on this noisy crop is sparse; GFA is the working WM contrast.
    """
    gfa_path = os.path.join(study_root, "csd", "noisy", "gfa.npy")
    if os.path.isfile(gfa_path):
        logging.info("Using noisy CSD GFA for locator: %s", gfa_path)
        return np.nan_to_num(np.load(gfa_path), nan=0.0), "noisy GFA"

    cache_path = cache_path or os.path.join(study_root, "figures", "noisy_fa.npy")
    if os.path.isfile(cache_path):
        logging.info("Loading cached noisy FA: %s", cache_path)
        return np.load(cache_path), "noisy FA"

    arrays_root = os.path.join(study_root, "arrays")
    try:
        data, bvals, bvecs = _load_noisy_volume(arrays_root, "noisy")
    except FileNotFoundError:
        gfa_path = os.path.join(study_root, "csd", "noisy", "gfa.npy")
        if os.path.isfile(gfa_path):
            logging.warning("Noisy DWI missing; using CSD GFA for locator/scout")
            return np.nan_to_num(np.load(gfa_path), nan=0.0), "noisy GFA"
        raise

    b0_idx = np.where(bvals < 50)[0]
    b0 = data[..., int(b0_idx[0])] if len(b0_idx) else data.mean(axis=-1)
    air_thr = B0_AIR_FRAC * float(np.nanmax(b0))
    mask = np.isfinite(b0) & (b0 > air_thr)
    logging.info("Fitting noisy DTI FA on mask=%d voxels", int(np.sum(mask)))
    maps = compute_dti_maps(data, bvals, bvecs)
    fa = np.nan_to_num(np.asarray(maps["fa"], dtype=np.float32), nan=0.0)
    fa = np.where(mask, fa, 0.0)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, fa)
    logging.info("Cached noisy FA: %s", cache_path)
    return fa, "noisy FA"


def _b0_map(study_root: str, shape: Tuple[int, ...]) -> np.ndarray:
    arrays_root = os.path.join(study_root, "arrays")
    try:
        data, bvals, _ = _load_noisy_volume(arrays_root, "noisy")
    except FileNotFoundError:
        return np.zeros(shape[:3], dtype=np.float32)
    b0_idx = np.where(bvals < 50)[0]
    b0 = data[..., int(b0_idx[0])] if len(b0_idx) else data.mean(axis=-1)
    return np.asarray(b0, dtype=np.float32)


def _slice_index_range(spec: Dict[str, Any], axis_len: int) -> List[int]:
    lo = max(0, int(spec["index_lo"]))
    hi = min(axis_len - 1, int(spec["index_hi"]))
    idxs = list(range(lo, hi + 1))
    if "index_lo_alt" in spec:
        lo2 = max(0, int(spec["index_lo_alt"]))
        hi2 = min(axis_len - 1, int(spec["index_hi_alt"]))
        idxs.extend(range(lo2, hi2 + 1))
    return idxs


def _window_starts(spec: Dict[str, Any], h: int, w: int) -> Tuple[List[int], range]:
    i_starts: List[int] = []
    i0 = max(0, int(spec["b0_lo"]))
    i1 = min(h - WINDOW, int(spec["b0_hi"]))
    i_starts.extend(range(i0, i1 + 1, STRIDE))
    if "b0_lo_alt" in spec:
        i0a = max(0, int(spec["b0_lo_alt"]))
        i1a = min(h - WINDOW, int(spec["b0_hi_alt"]))
        i_starts.extend(range(i0a, i1a + 1, STRIDE))
    j0 = max(0, int(spec["b1_lo"]))
    j1 = min(w - WINDOW, int(spec["b1_hi"]))
    return i_starts, range(j0, j1 + 1, STRIDE)


def _prefer_bonus(spec: Dict[str, Any], i: int, j: int, h: int, w: int) -> float:
    """Small score nudge toward CC-center / superior CR / peripheral gyral WM."""
    prefer = spec.get("prefer")
    cy, cx = 0.5 * (h - WINDOW), 0.5 * (w - WINDOW)
    if prefer == "central":
        dist = ((i - cy) ** 2 + (j - cx) ** 2) ** 0.5
        return -0.002 * dist
    if prefer == "superior":
        # Coronal bbox other axes are (x, z); higher j is superior when axis=1.
        return 0.001 * float(j)
    if prefer == "peripheral":
        dist = ((i - cy) ** 2 + (j - cx) ** 2) ** 0.5
        return 0.002 * dist
    return 0.0


def score_window(
    fa_win: np.ndarray,
    b0_win: np.ndarray,
    gfa_win: Optional[np.ndarray],
    b0_bright_thr: float,
    b0_air_thr: float,
) -> Optional[Tuple[float, Dict[str, float]]]:
    if fa_win.shape != (WINDOW, WINDOW) or b0_win.shape != (WINDOW, WINDOW):
        return None
    inside = b0_win > b0_air_thr
    inside_frac = float(np.mean(inside))
    if inside_frac < MIN_INSIDE_FRAC:
        return None
    mean_fa = float(np.mean(fa_win[inside])) if np.any(inside) else 0.0
    if mean_fa < FA_MEAN_MIN:
        return None
    mean_gfa = 0.0
    if gfa_win is not None and gfa_win.shape == fa_win.shape:
        mean_gfa = float(np.mean(gfa_win[inside])) if np.any(inside) else 0.0
        if mean_gfa < GFA_MEAN_MIN:
            return None
    # CSF is dark on FA and bright on b0; AND (not OR) so WM is not dropped.
    csf = inside & (fa_win < FA_CSF_MAX) & (b0_win >= b0_bright_thr)
    csf_frac = float(np.mean(csf))
    if csf_frac > MAX_CSF_FRAC:
        return None
    stats = {
        "mean_fa": mean_fa,
        "mean_gfa": mean_gfa,
        "csf_frac": csf_frac,
        "inside_frac": inside_frac,
    }
    return mean_fa + 0.35 * mean_gfa - 0.5 * csf_frac, stats


def scout_roi(
    spec: Dict[str, Any],
    fa: np.ndarray,
    b0: np.ndarray,
    b0_air_thr: float,
    b0_bright_thr: float,
    gfa: Optional[np.ndarray] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    axis = int(spec["axis"])
    shape = fa.shape
    hits: List[Dict[str, Any]] = []
    for idx in _slice_index_range(spec, shape[axis]):
        roi_ref = {"axis": axis, "index": idx, "bbox": [[0, 1], [0, 1]]}
        fa_2d = np.asarray(full_slice(fa, roi_ref), dtype=np.float32)
        b0_2d = np.asarray(full_slice(b0, roi_ref), dtype=np.float32)
        gfa_2d = (
            np.asarray(full_slice(gfa, roi_ref), dtype=np.float32)
            if gfa is not None
            else None
        )
        if fa_2d.ndim != 2:
            fa_2d = np.take(fa, idx, axis=axis)
            b0_2d = np.take(b0, idx, axis=axis)
            gfa_2d = np.take(gfa, idx, axis=axis) if gfa is not None else None
        h, w = fa_2d.shape
        i_range, j_range = _window_starts(spec, h, w)
        for i in i_range:
            for j in j_range:
                fa_win = fa_2d[i : i + WINDOW, j : j + WINDOW]
                b0_win = b0_2d[i : i + WINDOW, j : j + WINDOW]
                gfa_win = (
                    gfa_2d[i : i + WINDOW, j : j + WINDOW]
                    if gfa_2d is not None
                    else None
                )
                scored = score_window(
                    fa_win, b0_win, gfa_win, b0_bright_thr, b0_air_thr
                )
                if scored is None:
                    continue
                score, stats = scored
                score = score + _prefer_bonus(spec, i, j, h, w)
                hits.append(
                    {
                        "name": spec["name"],
                        "axis": axis,
                        "index": int(idx),
                        "bbox": [[int(i), int(i + WINDOW)], [int(j), int(j + WINDOW)]],
                        "score": float(score),
                        "mean_fa": stats["mean_fa"],
                        "mean_gfa": stats["mean_gfa"],
                        "csf_frac": stats["csf_frac"],
                        "description": spec["description"],
                    }
                )
    hits.sort(key=lambda d: d["score"], reverse=True)
    return hits[:top_k]


def write_scout_png(
    fa: np.ndarray,
    roi: Dict[str, Any],
    out_path: str,
    title: str,
    gfa: Optional[np.ndarray] = None,
) -> str:
    n = 2 if gfa is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    plot_locator_panel(axes[0][0], full_slice(fa, roi), roi, title=f"{title} (FA)")
    if gfa is not None:
        plot_locator_panel(
            axes[0][1],
            np.nan_to_num(full_slice(gfa, roi), nan=0.0),
            roi,
            title=f"{title} (GFA)",
        )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logging.info("Wrote scout preview: %s", out_path)
    return out_path


def format_roi_yaml(rois: Sequence[Dict[str, Any]]) -> str:
    payload = {"rois": []}
    for roi in rois:
        payload["rois"].append(
            {
                "name": roi["name"],
                "axis": int(roi["axis"]),
                "index": int(roi["index"]),
                "bbox": roi["bbox"],
                "description": (
                    f"{roi['description']} (scout mean FA={roi['mean_fa']:.3f}, "
                    f"mean GFA={roi.get('mean_gfa', 0.0):.3f}, "
                    f"CSF frac={roi['csf_frac']:.3f})."
                ),
            }
        )
    return yaml.safe_dump(payload, sort_keys=False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Scout 10x10 WM ROIs on noisy Stanford FA"
    )
    parser.add_argument("--study-root", default=None)
    parser.add_argument("--out-dir", default=None, help="Directory for scout_*.png")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    study_root = args.study_root or os.path.join(
        repo_root, "tmp", "paper_final_k16_stanford_fixels"
    )
    out_dir = args.out_dir or os.path.join(study_root, "figures")

    fa, contrast = load_locator_contrast(study_root)
    gfa_path = os.path.join(study_root, "csd", "noisy", "gfa.npy")
    gfa = None
    if os.path.isfile(gfa_path):
        gfa = np.nan_to_num(np.load(gfa_path), nan=0.0)
    b0 = _b0_map(study_root, fa.shape)
    b0_air_thr = B0_AIR_FRAC * float(np.nanmax(b0)) if np.nanmax(b0) > 0 else 0.0
    in_brain = b0 > b0_air_thr
    if np.any(in_brain):
        b0_bright_thr = float(np.quantile(b0[in_brain], B0_BRIGHT_Q))
    else:
        b0_bright_thr = float("inf")
    logging.info(
        "Scout contrast=%s shape=%s b0_air=%.4f b0_bright=%.4f",
        contrast,
        fa.shape,
        b0_air_thr,
        b0_bright_thr,
    )

    chosen: List[Dict[str, Any]] = []
    for spec in ROI_SPECS:
        hits = scout_roi(
            spec, fa, b0, b0_air_thr, b0_bright_thr, gfa=gfa, top_k=args.top_k
        )
        if not hits:
            logging.warning("No 10x10 WM window found for %s", spec["name"])
            continue
        best = hits[0]
        chosen.append(best)
        logging.info(
            "Best %s: axis=%s index=%s bbox=%s mean_fa=%.3f mean_gfa=%.3f csf_frac=%.3f",
            best["name"],
            best["axis"],
            best["index"],
            best["bbox"],
            best["mean_fa"],
            best.get("mean_gfa", 0.0),
            best["csf_frac"],
        )
        for rank, hit in enumerate(hits, start=1):
            logging.info(
                "  candidate %d: index=%s bbox=%s mean_fa=%.3f mean_gfa=%.3f "
                "csf_frac=%.3f score=%.3f",
                rank,
                hit["index"],
                hit["bbox"],
                hit["mean_fa"],
                hit.get("mean_gfa", 0.0),
                hit["csf_frac"],
                hit["score"],
            )
        title = (
            f"{best['name']}  axis={best['axis']} idx={best['index']}  "
            f"FA={best['mean_fa']:.2f}"
        )
        write_scout_png(
            fa,
            best,
            os.path.join(out_dir, f"scout_{best['name']}.png"),
            title=title,
            gfa=gfa,
        )

    print(format_roi_yaml(chosen))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
