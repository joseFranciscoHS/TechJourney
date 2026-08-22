"""CPU scout for 10x10x10 white-matter cubes on the Stanford training crop.

Searches noisy DTI FA (DIPY median_otsu + FA > 0.3 WM mask) for cubes with
high mean FA and high WM fraction in the callosal, corona-radiata, and gyral
neighborhoods. Coordinates are crop-space (take_x=80, take_y=106, take_z=76),
not native Stanford HARDI. YAML still stores a 2D face (axis/index/bbox);
``plot_fixels.roi_to_cube`` reconstructs the 10^3 cube.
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

from paper_eval.plot_fixels import (
    CUBE_SIZE,
    _other_axes,
    full_slice,
    plane_roi,
    plot_locator_panel,
    roi_to_cube,
)
from paper_eval.wm_mask import (
    DEFAULT_FA_THR,
    dti_arm_dir,
    ensure_arm_dti,
    has_dti_maps,
    load_dti_maps,
)

WINDOW = CUBE_SIZE

# TODO: tech debt — FA_MEAN_MIN / WM_FRAC_MIN are advisor FA>0.3 heuristics on
# this noisy Stanford crop; if no cube reaches WM_FRAC_MIN, scout falls back
# to WM_FRAC_FALLBACK rather than lowering the FA threshold.
FA_MEAN_MIN = DEFAULT_FA_THR
WM_FRAC_MIN = 0.80
WM_FRAC_FALLBACK = 0.60
STRIDE = 1

# Named targets: mid-axial CC/crossing, mid-coronal corona radiata, sagittal
# gyral WM. Ranges are inclusive cube-origin limits on (axis, other[0], other[1]).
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
            "sagittal gyral WM blade (lateral high-FA, not midline ventricle)"
        ),
    },
]

# Previous (low-FA) cubes: nudge the new 10^3 windows toward those edges
# rather than the global FA maximum (single-fiber bundles).
ANCHOR_ORIGINS: Dict[str, Tuple[int, int, int]] = {
    "callosal_crossing": (36, 52, 36),
    "corona_radiata_crossing": (56, 53, 47),
    "gyral_blade": (21, 19, 33),
}


def load_locator_contrast(
    study_root: str,
    cache_path: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Return noisy DTI FA for locators (WM-mask recipe), never CSD GFA."""
    fa_path = os.path.join(dti_arm_dir(study_root, "noisy"), "fa.npy")
    if os.path.isfile(fa_path):
        logging.info("Using noisy DTI FA for locator: %s", fa_path)
        return np.nan_to_num(np.load(fa_path), nan=0.0), "noisy FA"

    maps = ensure_arm_dti(study_root, "noisy")
    fa = np.nan_to_num(np.asarray(maps["fa"], dtype=np.float32), nan=0.0)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.save(cache_path, fa)
    return fa, "noisy FA"


def _origin_range(lo: int, hi: int, axis_len: int, size: int) -> List[int]:
    start = max(0, int(lo))
    stop = min(axis_len - size, int(hi))
    if stop < start:
        return []
    return list(range(start, stop + 1, STRIDE))


def _cube_origin_ranges(
    spec: Dict[str, Any], shape: Sequence[int], size: int = WINDOW
) -> Tuple[List[int], List[int], List[int]]:
    """Origin lists (x0, y0, z0) for 10^3 cubes inside ``spec`` bounds."""
    axis = int(spec["axis"])
    other = _other_axes(axis)
    ax_starts = _origin_range(
        spec["index_lo"], spec["index_hi"], int(shape[axis]), size
    )
    if "index_lo_alt" in spec:
        ax_starts.extend(
            _origin_range(
                spec["index_lo_alt"],
                spec["index_hi_alt"],
                int(shape[axis]),
                size,
            )
        )
    o0_starts = _origin_range(spec["b0_lo"], spec["b0_hi"], int(shape[other[0]]), size)
    if "b0_lo_alt" in spec:
        o0_starts.extend(
            _origin_range(
                spec["b0_lo_alt"],
                spec["b0_hi_alt"],
                int(shape[other[0]]),
                size,
            )
        )
    o1_starts = _origin_range(spec["b1_lo"], spec["b1_hi"], int(shape[other[1]]), size)
    starts = [[] for _ in range(3)]
    starts[axis] = sorted(set(ax_starts))
    starts[other[0]] = sorted(set(o0_starts))
    starts[other[1]] = sorted(set(o1_starts))
    return starts[0], starts[1], starts[2]


def _prefer_bonus_3d(
    spec: Dict[str, Any], x0: int, y0: int, z0: int, shape: Sequence[int]
) -> float:
    """Small score nudge toward CC-center / superior CR / peripheral gyral WM."""
    prefer = spec.get("prefer")
    cx = 0.5 * (int(shape[0]) - WINDOW)
    cy = 0.5 * (int(shape[1]) - WINDOW)
    cz = 0.5 * (int(shape[2]) - WINDOW)
    if prefer == "central":
        dist = ((x0 - cx) ** 2 + (y0 - cy) ** 2 + (z0 - cz) ** 2) ** 0.5
        return -0.002 * dist
    if prefer == "superior":
        return 0.001 * float(z0)
    if prefer == "peripheral":
        dist = ((x0 - cx) ** 2 + (y0 - cy) ** 2) ** 0.5
        return 0.002 * dist
    return 0.0


def _anchor_bonus(name: str, x0: int, y0: int, z0: int) -> float:
    anchor = ANCHOR_ORIGINS.get(name)
    if anchor is None:
        return 0.0
    dist = abs(x0 - anchor[0]) + abs(y0 - anchor[1]) + abs(z0 - anchor[2])
    return -0.01 * float(dist)


def score_cube(
    fa_cube: np.ndarray,
    wm_frac_min: float = WM_FRAC_MIN,
    fa_mean_min: float = FA_MEAN_MIN,
    fa_thr: float = DEFAULT_FA_THR,
) -> Optional[Tuple[float, Dict[str, float]]]:
    """Score a 10^3 FA cube; None if it fails the WM/FA gates."""
    if fa_cube.shape != (WINDOW, WINDOW, WINDOW):
        return None
    fa = np.nan_to_num(np.asarray(fa_cube, dtype=np.float32), nan=0.0)
    mean_fa = float(np.mean(fa))
    if mean_fa < fa_mean_min:
        return None
    wm_frac = float(np.mean(fa > fa_thr))
    if wm_frac < wm_frac_min:
        return None
    stats = {"mean_fa": mean_fa, "wm_frac": wm_frac, "max_fa": float(np.max(fa))}
    return mean_fa + 0.5 * wm_frac, stats


def cube_to_roi(
    name: str,
    axis: int,
    x0: int,
    y0: int,
    z0: int,
    size: int = WINDOW,
    **extra: Any,
) -> Dict[str, Any]:
    """YAML-style 2D ROI whose ``roi_to_cube`` recovers this 10^3 window."""
    cube = (
        (x0, x0 + size),
        (y0, y0 + size),
        (z0, z0 + size),
    )
    roi = plane_roi(cube, axis, name=name)
    roi.update(extra)
    roi["name"] = name
    return roi


def scout_cube_roi(
    spec: Dict[str, Any],
    fa: np.ndarray,
    wm_frac_min: float = WM_FRAC_MIN,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    shape = fa.shape[:3]
    x_starts, y_starts, z_starts = _cube_origin_ranges(spec, shape)
    hits: List[Dict[str, Any]] = []
    axis = int(spec["axis"])
    for x0 in x_starts:
        for y0 in y_starts:
            for z0 in z_starts:
                cube = fa[x0 : x0 + WINDOW, y0 : y0 + WINDOW, z0 : z0 + WINDOW]
                scored = score_cube(cube, wm_frac_min=wm_frac_min)
                if scored is None:
                    continue
                score, stats = scored
                score = (
                    score
                    + _prefer_bonus_3d(spec, x0, y0, z0, shape)
                    + _anchor_bonus(spec["name"], x0, y0, z0)
                )
                roi = cube_to_roi(
                    spec["name"],
                    axis,
                    x0,
                    y0,
                    z0,
                    score=float(score),
                    mean_fa=stats["mean_fa"],
                    wm_frac=stats["wm_frac"],
                    max_fa=stats["max_fa"],
                    origin=[int(x0), int(y0), int(z0)],
                    description=spec["description"],
                )
                hits.append(roi)
    hits.sort(key=lambda d: d["score"], reverse=True)
    return hits[:top_k]


def write_scout_png(
    fa: np.ndarray,
    roi: Dict[str, Any],
    out_path: str,
    title: str,
    wm: Optional[np.ndarray] = None,
) -> str:
    n = 2 if wm is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    plot_locator_panel(axes[0][0], full_slice(fa, roi), roi, title=f"{title} (FA)")
    if wm is not None:
        plot_locator_panel(
            axes[0][1],
            np.asarray(full_slice(wm, roi), dtype=np.float32),
            roi,
            title=f"{title} (WM)",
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
                    f"WM frac={roi.get('wm_frac', 0.0):.3f}, "
                    f"max FA={roi.get('max_fa', 0.0):.3f})."
                ),
            }
        )
    return yaml.safe_dump(payload, sort_keys=False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Scout 10x10x10 WM cubes on noisy Stanford FA (FA>0.3)"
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

    maps = (
        load_dti_maps(dti_arm_dir(study_root, "noisy"))
        if has_dti_maps(dti_arm_dir(study_root, "noisy"))
        else ensure_arm_dti(study_root, "noisy")
    )
    fa = np.nan_to_num(np.asarray(maps["fa"], dtype=np.float32), nan=0.0)
    wm = np.asarray(maps["wm_mask"], dtype=bool)
    logging.info(
        "Scout FA shape=%s mean=%.3f wm_voxels=%d",
        fa.shape,
        float(np.mean(fa[wm])) if np.any(wm) else 0.0,
        int(np.sum(wm)),
    )

    chosen: List[Dict[str, Any]] = []
    for spec in ROI_SPECS:
        hits = scout_cube_roi(spec, fa, wm_frac_min=WM_FRAC_MIN, top_k=args.top_k)
        used_frac = WM_FRAC_MIN
        anchor = ANCHOR_ORIGINS.get(spec["name"])
        far_from_anchor = False
        if hits and anchor is not None:
            o = hits[0].get("origin") or [0, 0, 0]
            # TODO: tech debt — L1>15 "far from previous cube" is an unvalidated
            # neighborhood size; it only exists so FA>0.3 cubes stay on CC/CR/gyral
            # anatomy instead of drifting to the highest-FA single-fiber WM.
            far_from_anchor = (
                abs(int(o[0]) - anchor[0])
                + abs(int(o[1]) - anchor[1])
                + abs(int(o[2]) - anchor[2])
            ) > 15
        if (not hits) or far_from_anchor:
            logging.warning(
                "Retrying %s at WM_FRAC_FALLBACK=%.2f (hits=%d far=%s)",
                spec["name"],
                WM_FRAC_FALLBACK,
                len(hits),
                far_from_anchor,
            )
            hits = scout_cube_roi(
                spec, fa, wm_frac_min=WM_FRAC_FALLBACK, top_k=args.top_k
            )
            used_frac = WM_FRAC_FALLBACK
        if not hits:
            logging.warning("No 10x10x10 WM cube found for %s", spec["name"])
            continue
        best = hits[0]
        best["wm_frac_gate"] = used_frac
        chosen.append(best)
        cube = roi_to_cube(best, fa.shape)
        logging.info(
            "Best %s: axis=%s index=%s bbox=%s origin=%s cube=%s "
            "mean_fa=%.3f wm_frac=%.3f gate=%.2f",
            best["name"],
            best["axis"],
            best["index"],
            best["bbox"],
            best.get("origin"),
            cube,
            best["mean_fa"],
            best.get("wm_frac", 0.0),
            used_frac,
        )
        for rank, hit in enumerate(hits, start=1):
            logging.info(
                "  candidate %d: index=%s bbox=%s origin=%s mean_fa=%.3f "
                "wm_frac=%.3f score=%.3f",
                rank,
                hit["index"],
                hit["bbox"],
                hit.get("origin"),
                hit["mean_fa"],
                hit.get("wm_frac", 0.0),
                hit["score"],
            )
        title = (
            f"{best['name']}  axis={best['axis']} idx={best['index']}  "
            f"FA={best['mean_fa']:.2f} WM={best.get('wm_frac', 0.0):.2f}"
        )
        write_scout_png(
            fa,
            best,
            os.path.join(out_dir, f"scout_{best['name']}.png"),
            title=title,
            wm=wm.astype(np.float32),
        )

    print(format_roi_yaml(chosen))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
