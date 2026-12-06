"""Sequential-K edge check: clip PSNR-ROI on volumes 0..K-2 versus K-1..G-1."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from paper_eval.dbrain_dti_rows import (
    array_dwi_native01,
    load_inventory,
    load_reference,
)
from paper_eval.tier0b_batch import INVENTORY
from utils.eval_protocol import (
    POSTPROCESS_VARIANTS,
    PRIMARY_POSTPROCESS,
    apply_reconstruction_eval_protocol,
    compute_roi_mask,
)
from utils.metrics import compute_metrics

PAIRS = (
    ("drcnet_seq_k16", "drcnet_rgs_k16_s010"),
    ("restormer_seq_k16", "restormer_rgs_k16_s010"),
)


def sequential_edge_split(g: int, k: int):
    if not 2 <= k <= g:
        raise ValueError(f"edge_split_bad_k k={k} g={g}")
    idx = np.arange(g)
    return idx[: k - 1], idx[k - 1 :]


def edge_subset_metrics(native01, gt01, *, k: int, roi_threshold: float) -> dict:
    if native01.shape != gt01.shape:
        raise ValueError(f"edge_shape_mismatch {native01.shape} != {gt01.shape}")
    # Omega_ROI^eval over all G DWIs, shared by the edge and interior subsets.
    roi = compute_roi_mask(gt01, roi_threshold)
    out = apply_reconstruction_eval_protocol(
        native01, gt01, **POSTPROCESS_VARIANTS[PRIMARY_POSTPROCESS]
    )
    edge, interior = sequential_edge_split(gt01.shape[-1], k)
    res = {"roi_voxels": int(roi.sum())}
    for name, sel in (("full", slice(None)), ("edge", edge), ("interior", interior)):
        scored = compute_metrics(
            gt01[..., sel], out[..., sel], metrics=["psnr"], mask=roi
        )
        res[name] = float(scored["psnr"])
    return res


def retrain_edge(seq: dict, rgs: dict, *, max_edge_drop_db: float = 1.0) -> bool:
    # TODO: tech debt — the 1 dB edge drop and the sign-flip rule are provisional thresholds.
    drop = seq["interior"] - seq["edge"]
    flips = (rgs["full"] > seq["full"]) != (rgs["interior"] > seq["interior"])
    return bool(drop > max_edge_drop_db or flips)


def build_report(ref, arrays_root: Path, *, k: int, max_edge_drop_db: float) -> dict:
    gt = ref.gt_full01[..., ref.nb0 :]
    pairs = []
    for seq_id, rgs_id in PAIRS:
        seq_path = arrays_root / seq_id / f"denoised_{seq_id}.npy"
        rgs_path = arrays_root / rgs_id / f"denoised_{rgs_id}.npy"
        if not seq_path.is_file() or not rgs_path.is_file():
            logging.warning("edge pair skipped, missing %s or %s", seq_path, rgs_path)
            continue
        seq = edge_subset_metrics(
            array_dwi_native01(seq_path, ref),
            gt,
            k=k,
            roi_threshold=ref.roi_threshold,
        )
        rgs = edge_subset_metrics(
            array_dwi_native01(rgs_path, ref),
            gt,
            k=k,
            roi_threshold=ref.roi_threshold,
        )
        pairs.append(
            {
                "sequential": seq_id,
                "rgs": rgs_id,
                "sequential_metrics": seq,
                "rgs_metrics": rgs,
                "retrain_edge": retrain_edge(
                    seq, rgs, max_edge_drop_db=max_edge_drop_db
                ),
            }
        )
    return {
        "k": k,
        "pairs": pairs,
        "retrain_edge": any(pair["retrain_edge"] for pair in pairs),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arrays-root", type=Path, required=True)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-edge-drop-db", type=float, default=1.0)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    ref = load_reference(load_inventory(root / INVENTORY)["reference"], root)
    payload = build_report(
        ref,
        args.arrays_root,
        k=args.k,
        max_edge_drop_db=args.max_edge_drop_db,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"pairs": len(payload["pairs"]), "retrain_edge": payload["retrain_edge"]}
        )
    )


if __name__ == "__main__":
    main()
