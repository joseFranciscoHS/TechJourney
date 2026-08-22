"""Companion Stanford fixel figures without FA>0.3 WM blanking.

Reads CSD peaks from ``csd_brain/`` (fitted on the DIPY median_otsu brain
mask) and draws the same 3 ROIs x 3 planes as ``plot_fixels.py``. Glyphs
outside the brain mask stay blank; FA<0.3 tissue inside the cubes is shown.
Writes ``stanford_fixels_{name}_unmasked.png`` so the WM-masked paper PNGs
are left as reference.
"""

from __future__ import annotations

import logging
import os
import shutil
from typing import Dict, Optional

import numpy as np

from paper_eval.plot_fixels import (
    TRIPLANAR_ARMS,
    _load_locator_vol,
    load_rois,
    plot_region_triplanar,
)

FIG_SUFFIX = "_unmasked"
DEFAULT_CSD_SUBDIR = "csd_brain"


def unmasked_figure_filename(name: str) -> str:
    """Paper/study PNG name that does not collide with WM-masked figures."""
    return f"stanford_fixels_{name}{FIG_SUFFIX}.png"


def load_brain_plot_mask(study_root: str) -> np.ndarray:
    """Require noisy brain mask; do not silently fall back to WM."""
    path = os.path.join(study_root, "dti", "noisy", "brain_mask.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Brain mask required for unmasked glyphs not found: {path}"
        )
    mask = np.load(path).astype(bool)
    logging.info(
        "Loaded brain mask for glyphs: %s (%d voxels)", path, int(np.sum(mask))
    )
    return mask


def load_peaks_by_arm(
    csd_root: str, arms: list[str]
) -> tuple[list[str], Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    peaks_by_arm: Dict[str, Dict[str, np.ndarray]] = {}
    background_by_arm: Dict[str, np.ndarray] = {}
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
    return present, peaks_by_arm, background_by_arm


def main(argv: Optional[list[str]] = None) -> None:
    """CLI: triplanar per-region figures from brain-masked CSD peaks."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Plot Stanford CSD fixel glyphs without FA>0.3 WM blanking"
    )
    parser.add_argument("--study-root", default=None)
    parser.add_argument(
        "--rois",
        default=None,
        help="Path to stanford_fixel_rois.yaml (default: beside plot_fixels.py)",
    )
    parser.add_argument("--arms", default=TRIPLANAR_ARMS)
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
        "--csd-subdir",
        default=DEFAULT_CSD_SUBDIR,
        help="Study-relative CSD dir (default: csd_brain)",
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
    csd_root = os.path.join(study_root, args.csd_subdir)

    rois = load_rois(rois_path)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    present, peaks_by_arm, background_by_arm = load_peaks_by_arm(csd_root, arms)
    if not present:
        raise SystemExit(f"No CSD arms found under {csd_root}")
    missing = [a for a in arms if a not in present]
    if missing:
        raise SystemExit(
            f"Refusing per-region paper figures; missing CSD arms: {missing}"
        )

    locator_vol, locator_title = _load_locator_vol(study_root, args.locator_vol)
    brain_mask = load_brain_plot_mask(study_root)

    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(paper_dir, exist_ok=True)
    for roi in rois:
        name = str(roi.get("name", "region"))
        fname = unmasked_figure_filename(name)
        study_out = os.path.join(fig_dir, fname)
        plot_region_triplanar(
            roi,
            present,
            peaks_by_arm,
            background_by_arm,
            locator_vol,
            study_out,
            locator_title=locator_title,
            wm_mask=brain_mask,
        )
        paper_out = os.path.join(paper_dir, fname)
        shutil.copy2(study_out, paper_out)
        logging.info("Copied unmasked triplanar figure to %s", paper_out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
