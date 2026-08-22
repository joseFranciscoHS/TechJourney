"""DIPY brain + white-matter mask on the Stanford training crop.

Follows the advisor recipe (median_otsu → TensorModel → FA > 0.3), matching
the FA-based tracking intro rather than Stanford labels. Applied to the
exported crop ``(take_x=80, take_y=106, take_z=76)``, not native HARDI FOV.
Volume 0 of each exported arm is a b0, so ``vol_idx=[0]`` is valid.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Sequence, Tuple

import dipy.reconst.dti as dti
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.segment.mask import median_otsu

DEFAULT_FA_THR = 0.3
MEDIAN_RADIUS = 4
NUMPASS = 2
VOL_IDX = (0,)
FIGURE_ARMS = ("noisy", "mppca", "drcnet3d", "restormer3d", "restormer3d_large")


def bvecs_as_n_by_3(bvecs: np.ndarray) -> np.ndarray:
    """Return bvecs as (V, 3); exported FSL files are 3xV."""
    arr = np.asarray(bvecs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"bvecs must be 2D, got shape={arr.shape}")
    if arr.shape[0] == 3 and arr.shape[1] != 3:
        return arr.T
    if arr.shape[1] == 3:
        return arr
    raise ValueError(f"bvecs shape {arr.shape} is neither (3, V) nor (V, 3)")


def white_matter_from_fa(fa: np.ndarray, fa_thr: float = DEFAULT_FA_THR) -> np.ndarray:
    """Boolean WM mask: ``fa > fa_thr`` (advisor: FA > 0.3)."""
    fa_arr = np.nan_to_num(np.asarray(fa, dtype=np.float32), nan=0.0)
    return fa_arr > float(fa_thr)


def compute_brain_and_wm_mask(
    data_4d: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    fa_thr: float = DEFAULT_FA_THR,
    median_radius: int = MEDIAN_RADIUS,
    numpass: int = NUMPASS,
    vol_idx: Sequence[int] = VOL_IDX,
) -> Dict[str, np.ndarray]:
    """Brain mask + DTI FA + WM mask on a 4D crop volume.

    Returns:
        dict with ``fa`` (float32), ``brain_mask`` (bool), ``wm_mask`` (bool).
        FA is zeroed outside the brain mask.
    """
    if data_4d.ndim != 4:
        raise ValueError(f"expected 4D DWI, got ndim={data_4d.ndim}")
    bvals = np.asarray(bvals, dtype=np.float64).ravel()
    bvecs_n3 = bvecs_as_n_by_3(bvecs)
    if bvals.shape[0] != data_4d.shape[-1]:
        raise ValueError(
            f"bvals length {bvals.shape[0]} != n_volumes {data_4d.shape[-1]}"
        )
    if float(bvals[0]) >= 50.0:
        logging.warning(
            "Advisor recipe uses vol_idx=[0] as b0, but bvals[0]=%.1f", bvals[0]
        )
    # TODO: tech debt — median_otsu runs on the training crop, not native
    # Stanford HARDI FOV; brain/WM extent can differ from the DIPY tutorial.
    _, brain_mask = median_otsu(
        data_4d,
        vol_idx=list(vol_idx),
        median_radius=int(median_radius),
        numpass=int(numpass),
    )
    brain_mask = np.asarray(brain_mask, dtype=bool)
    gtab = gradient_table(bvals, bvecs=bvecs_n3)
    tenfit = dti.TensorModel(gtab).fit(data_4d, mask=brain_mask)
    fa = np.nan_to_num(np.asarray(tenfit.fa, dtype=np.float32), nan=0.0)
    fa = np.where(brain_mask, fa, 0.0)
    wm_mask = white_matter_from_fa(fa, fa_thr) & brain_mask
    logging.info(
        "WM mask: brain=%d wm=%d (FA > %.2f, %.1f%% of brain)",
        int(np.sum(brain_mask)),
        int(np.sum(wm_mask)),
        fa_thr,
        100.0 * float(np.sum(wm_mask)) / max(int(np.sum(brain_mask)), 1),
    )
    return {
        "fa": fa.astype(np.float32, copy=False),
        "brain_mask": brain_mask,
        "wm_mask": wm_mask,
    }


def save_dti_maps(out_dir: str, maps: Dict[str, np.ndarray]) -> Dict[str, str]:
    """Write fa.npy, brain_mask.npy, wm_mask.npy under ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "fa": os.path.join(out_dir, "fa.npy"),
        "brain_mask": os.path.join(out_dir, "brain_mask.npy"),
        "wm_mask": os.path.join(out_dir, "wm_mask.npy"),
    }
    np.save(paths["fa"], np.asarray(maps["fa"], dtype=np.float32))
    np.save(paths["brain_mask"], np.asarray(maps["brain_mask"], dtype=np.uint8))
    np.save(paths["wm_mask"], np.asarray(maps["wm_mask"], dtype=np.uint8))
    logging.info("Saved DTI/WM maps to %s", out_dir)
    return paths


def load_dti_maps(out_dir: str) -> Dict[str, np.ndarray]:
    """Load maps written by ``save_dti_maps``."""
    return {
        "fa": np.load(os.path.join(out_dir, "fa.npy")),
        "brain_mask": np.load(os.path.join(out_dir, "brain_mask.npy")).astype(bool),
        "wm_mask": np.load(os.path.join(out_dir, "wm_mask.npy")).astype(bool),
    }


def dti_arm_dir(study_root: str, arm: str) -> str:
    return os.path.join(study_root, "dti", arm)


def has_dti_maps(out_dir: str) -> bool:
    return all(
        os.path.isfile(os.path.join(out_dir, name))
        for name in ("fa.npy", "brain_mask.npy", "wm_mask.npy")
    )


def load_arm_dwi(
    arrays_root: str, arm: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``arrays/<arm>/denoised_<arm>.npy`` + bvals/bvecs as (V,) and (V, 3)."""
    arm_dir = os.path.join(arrays_root, arm)
    npy = os.path.join(arm_dir, f"denoised_{arm}.npy")
    if not os.path.isfile(npy):
        raise FileNotFoundError(f"Missing denoised volume for arm '{arm}': {npy}")
    data = np.load(npy)
    bvals = np.loadtxt(os.path.join(arm_dir, "bvals")).ravel()
    bvecs = bvecs_as_n_by_3(np.loadtxt(os.path.join(arm_dir, "bvecs")))
    return data, bvals, bvecs


def ensure_arm_dti(
    study_root: str,
    arm: str,
    fa_thr: float = DEFAULT_FA_THR,
    overwrite: bool = False,
) -> Dict[str, np.ndarray]:
    """Return FA/brain/WM for ``arm``, computing and caching under ``dti/<arm>/``."""
    out_dir = dti_arm_dir(study_root, arm)
    if not overwrite and has_dti_maps(out_dir):
        logging.info("Loading cached DTI/WM maps: %s", out_dir)
        return load_dti_maps(out_dir)
    arrays_root = os.path.join(study_root, "arrays")
    data, bvals, bvecs = load_arm_dwi(arrays_root, arm)
    maps = compute_brain_and_wm_mask(data, bvals, bvecs, fa_thr=fa_thr)
    save_dti_maps(out_dir, maps)
    return maps


def load_shared_wm_mask(
    study_root: str,
    source_arm: str = "noisy",
    fa_thr: float = DEFAULT_FA_THR,
) -> np.ndarray:
    """WM mask used for CSD/scout/figures (noisy arm, so columns share voxels)."""
    maps = ensure_arm_dti(study_root, source_arm, fa_thr=fa_thr)
    shared_path = os.path.join(study_root, "dti", "shared_wm_mask.npy")
    os.makedirs(os.path.dirname(shared_path), exist_ok=True)
    np.save(shared_path, maps["wm_mask"].astype(np.uint8))
    return maps["wm_mask"]


def load_shared_brain_mask(
    study_root: str,
    source_arm: str = "noisy",
    fa_thr: float = DEFAULT_FA_THR,
) -> np.ndarray:
    """Brain mask (median_otsu, no FA cut) for unmasked companion CSD/figures."""
    maps = ensure_arm_dti(study_root, source_arm, fa_thr=fa_thr)
    shared_path = os.path.join(study_root, "dti", "shared_brain_mask.npy")
    os.makedirs(os.path.dirname(shared_path), exist_ok=True)
    np.save(shared_path, maps["brain_mask"].astype(np.uint8))
    return maps["brain_mask"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute DIPY median_otsu + DTI FA>0.3 WM masks per arm"
    )
    parser.add_argument("--study-root", default=None)
    parser.add_argument(
        "--arms",
        default=",".join(FIGURE_ARMS),
        help="Comma-separated arm labels matching arrays/<arm>/",
    )
    parser.add_argument("--fa-thr", type=float, default=DEFAULT_FA_THR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if dti/<arm>/ already exists",
    )
    args = parser.parse_args(argv)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    study_root = args.study_root or os.path.join(
        repo_root, "tmp", "paper_final_k16_stanford_fixels"
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arrays_root = os.path.join(study_root, "arrays")
    available = [
        a
        for a in arms
        if os.path.isfile(os.path.join(arrays_root, a, f"denoised_{a}.npy"))
    ]
    missing = [a for a in arms if a not in available]
    if missing:
        logging.warning("Skipping arms with no exported volume: %s", missing)
    if not available:
        raise SystemExit(f"No arms found under {arrays_root}")

    for arm in available:
        logging.info("=== DTI/WM arm=%s ===", arm)
        ensure_arm_dti(study_root, arm, fa_thr=args.fa_thr, overwrite=args.overwrite)
    if "noisy" in available:
        wm = load_shared_wm_mask(study_root, source_arm="noisy", fa_thr=args.fa_thr)
        logging.info("Shared noisy WM voxels: %d", int(np.sum(wm)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
