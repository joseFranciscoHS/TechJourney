"""Rewrite exported D-Brain bvecs sidecars from a corrected ExploreDTI gradient table.

Volumes are unchanged; only the bvecs file is replaced. The previous file is copied
to bvecs.corrupt_bmatrix_cols345 the first time.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

from utils.data import DBrainDataLoader

logger = logging.getLogger(__name__)


def rewrite_arm_bvecs(
    arm_dir: Path, bvals_ref: np.ndarray, bvecs_ref: np.ndarray
) -> bool:
    bvecs_path, bvals_path = arm_dir / "bvecs", arm_dir / "bvals"
    if not bvecs_path.exists():
        return False
    bvals = np.loadtxt(bvals_path).ravel()
    n = bvals.shape[0]
    if not np.allclose(bvals, bvals_ref[:n]):
        raise ValueError(f"{arm_dir}: bvals do not match the reference gradient table")
    backup = arm_dir / "bvecs.corrupt_bmatrix_cols345"
    if not backup.exists():
        shutil.copy2(bvecs_path, backup)
    np.savetxt(bvecs_path, bvecs_ref[:n].T, fmt="%.6f")  # same layout as save_arm
    return True


def rewrite_export_tree(
    arrays_root: Path, bvals_ref: np.ndarray, bvecs_ref: np.ndarray
) -> list[Path]:
    rewritten: list[Path] = []
    for bvecs_path in sorted(arrays_root.rglob("bvecs")):
        if rewrite_arm_bvecs(bvecs_path.parent, bvals_ref, bvecs_ref):
            rewritten.append(bvecs_path.parent)
            logger.info("Rewrote %s", bvecs_path)
    return rewritten


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-root", type=Path, required=True)
    parser.add_argument("--bvecs-path", type=Path, required=True)
    parser.add_argument("--bvalue", type=float, default=2500.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    gtab = DBrainDataLoader(
        nii_path="__unused__",
        bvecs_path=str(args.bvecs_path),
        bvalue=float(args.bvalue),
    ).load_gradient_table()
    rewritten = rewrite_export_tree(
        args.arrays_root,
        np.asarray(gtab.bvals, dtype=np.float64),
        np.asarray(gtab.bvecs, dtype=np.float64),
    )
    logger.info("Rewrote %d arm(s) under %s", len(rewritten), args.arrays_root)


if __name__ == "__main__":
    main()
