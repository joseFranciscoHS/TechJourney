"""Consolidate D-Brain protocol-v2 metrics into one versioned CSV.

Sources of truth (no recomputation):
  experiments/tier0b_results/infer_registry.jsonl
  experiments/tier0b_results/retrain_registry.jsonl
  experiments/tier0b_results/mds2s/<id>/{image,dti}_metrics.json + run_manifest.json
  experiments/tier0b_results/baselines/{image,dti} CSVs (fallback: tmp/image_v2, tmp/dti_v2)
  Patch2Self extra sigmas: experiments/tier0b_results/p2s/.../dti_metrics.json

Usage (from DWMRI/):
  uv run python -m paper_eval.tier0b_table --results experiments/tier0b_results
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from paper_eval.dbrain_dti_rows import PAPER_SIGMAS, load_inventory
from paper_eval.dti_metrics import DTI_PROTOCOL_VERSION
from paper_eval.tier0b_batch import (
    INVENTORY,
    MDS2S_SIGMAS,
    NOISE_SEED,
    REPLICATE_SEEDS,
    mds2s_id,
)
from paper_eval.tier0b_gates import ROI_VOXELS, load_registry
from utils.eval_protocol import IMAGE_PROTOCOL_VERSION

TABLE_NAME = "dbrain_v2_table.csv"
POST_CHECK_IDS = (
    "mds2s_s010",
    "drcnet_rgs_k16_s010",
    "restormer_rgs_k16_s010",
    "drcnet_supervised_s010",
    "restormer_supervised_s010",
)
BASELINE_PREFIXES = ("noisy_", "mppca_", "p2s_")
OUTPUT_FIELDS = (
    "id",
    "label",
    "sigma",
    "source",
    "psnr",
    "ssim",
    "mse",
    "psnr_roi",
    "ssim_roi",
    "mse_roi",
    "fa_mae",
    "md_mae_mm2_s",
    "ad_mae_mm2_s",
    "rd_mae_mm2_s",
    "n_params",
    "sec_per_volume",
    "gpu_name",
    "image_protocol_version",
    "dti_protocol_version",
    "roi_voxels",
    "noise_seed",
    "note",
)
P2S_SIGMA_DIR = {
    0.05: "0.05",
    0.10: "0.1",
    0.15: "0.15",
    0.20: "0.2",
}


def sigma_tag(sigma: float) -> str:
    return f"s{int(round(float(sigma) * 100)):03d}"


def baseline_ids() -> List[str]:
    ids: List[str] = []
    for prefix in ("noisy", "mppca", "p2s"):
        for sigma in PAPER_SIGMAS:
            ids.append(f"{prefix}_{sigma_tag(sigma)}")
    return ids


def neural_ids(inv: Mapping[str, Any]) -> List[str]:
    skip = ("noisy_", "mppca_", "p2s_", "mds2s_")
    return [
        str(row["id"]) for row in inv["rows"] if not str(row["id"]).startswith(skip)
    ]


def mds2s_ids() -> List[str]:
    ids = [mds2s_id(sigma) for sigma in MDS2S_SIGMAS]
    ids.append(mds2s_id(0.1) + "_mcdropout")
    return ids


def expected_ids(inv: Mapping[str, Any]) -> List[str]:
    return neural_ids(inv) + mds2s_ids() + baseline_ids()


def row_from_run(
    row_id: str,
    sigma: float,
    image: Mapping[str, Any],
    dti: Mapping[str, Any],
    *,
    noise_seed: int,
    label: str = "",
    source: str = "",
    note: str = "",
    control: Optional[Mapping[str, Any]] = None,
    hardware: Optional[Mapping[str, Any]] = None,
) -> dict:
    """One table row. Raises ValueError unless both protocols are v2."""
    if image.get("image_protocol_version") != IMAGE_PROTOCOL_VERSION:
        raise ValueError(f"{row_id}: image protocol")
    if dti.get("dti_protocol_version") != DTI_PROTOCOL_VERSION:
        raise ValueError(f"{row_id}: dti protocol")
    if image["roi_voxels"] != ROI_VOXELS or dti["dti_roi_voxels"] != ROI_VOXELS:
        raise ValueError(f"{row_id}: roi")
    if int(noise_seed) != NOISE_SEED:
        raise ValueError(f"{row_id}: noise seed {noise_seed}")
    clip = image["variants"]["clip"]  # never rescale_per_volume
    md = float(dti["md_mae"])
    flagged = note
    if row_id == "restormer_supervised_s010" and md > 4.0 * 5.945177124934158e-05:
        flagged = (note + "; " if note else "") + "md_mae_gt_4x_noisy_input"
    control = control or {}
    return {
        "id": row_id,
        "label": label or row_id,
        "sigma": float(sigma),
        "source": source,
        "psnr": float(clip["full"]["psnr"]),
        "ssim": float(clip["full"]["ssim"]),
        "mse": float(clip["full"]["mse"]),
        "psnr_roi": float(clip["roi"]["psnr"]),
        "ssim_roi": float(clip["roi"]["ssim"]),
        "mse_roi": float(clip["roi"]["mse"]),
        "fa_mae": float(dti["fa_mae"]),
        "md_mae_mm2_s": md,
        "ad_mae_mm2_s": _optional_float(dti.get("ad_mae")),
        "rd_mae_mm2_s": _optional_float(dti.get("rd_mae")),
        "n_params": control.get("n_params"),
        "sec_per_volume": _optional_float(control.get("sec_per_volume")),
        "gpu_name": (hardware or {}).get("gpu_name"),
        "image_protocol_version": int(image["image_protocol_version"]),
        "dti_protocol_version": int(dti["dti_protocol_version"]),
        "roi_voxels": int(image["roi_voxels"]),
        "noise_seed": int(noise_seed),
        "note": flagged,
    }


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def last_success(path: Path) -> Dict[str, dict]:
    """Last registry line per job_id; the surviving line must be success."""
    loaded = load_registry(path)
    out: Dict[str, dict] = {}
    for job_id, entry in loaded.items():
        if entry.get("status") != "success":
            raise ValueError(f"{job_id}: last registry status {entry.get('status')}")
        out[job_id] = entry
    return out


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sources(root: Path, *paths: Path) -> str:
    return ";".join(Path(os.path.relpath(path, root)).as_posix() for path in paths)


def _baseline_csv(results: Path, root: Path, name: str, tmp_dir: str) -> Path:
    versioned = results / "baselines" / name
    if versioned.is_file():
        return versioned
    return root / tmp_dir / name


def _csv_rows(path: Path) -> Dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["id"]: row for row in csv.DictReader(fh)}


def _image_from_csv(row: Mapping[str, str]) -> dict:
    return {
        "image_protocol_version": int(float(row["image_protocol_version"])),
        "roi_voxels": int(float(row["roi_voxels"])),
        "variants": {
            "clip": {
                "full": {
                    "psnr": float(row["clip_psnr"]),
                    "ssim": float(row["clip_ssim"]),
                    "mse": float(row["clip_mse"]),
                },
                "roi": {
                    "psnr": float(row["clip_psnr_roi"]),
                    "ssim": float(row["clip_ssim_roi"]),
                    "mse": float(row["clip_mse_roi"]),
                },
            },
            "rescale_per_volume": {
                "full": {
                    "psnr": float(row["rescale_psnr"]),
                    "ssim": float(row["rescale_ssim"]),
                },
                "roi": {
                    "psnr": float(row["rescale_psnr_roi"]),
                    "ssim": float(row["rescale_ssim_roi"]),
                },
            },
        },
    }


def _dti_from_mapping(row: Mapping[str, Any], *, md_key: str = "md_mae") -> dict:
    md = row.get(md_key, row.get("md_mae_mm2_s"))
    return {
        "dti_protocol_version": int(float(row["dti_protocol_version"])),
        "dti_roi_voxels": int(
            float(row.get("dti_roi_voxels") or row.get("roi_voxels") or ROI_VOXELS)
        ),
        "fa_mae": float(row["fa_mae"]),
        "md_mae": float(md),
        "ad_mae": _optional_float(row.get("ad_mae") or row.get("ad_mae_mm2_s")),
        "rd_mae": _optional_float(row.get("rd_mae") or row.get("rd_mae_mm2_s")),
    }


def _sigma_of(inv: Mapping[str, Any], row_id: str) -> float:
    for row in inv["rows"]:
        if row["id"] == row_id:
            return float(row["sigma"])
    if row_id.startswith("mds2s_s"):
        tag = row_id.removeprefix("mds2s_s").removesuffix("_mcdropout")
        return int(tag) / 100.0
    if row_id.startswith(BASELINE_PREFIXES):
        tag = row_id.rsplit("_", 1)[-1]
        return int(tag.removeprefix("s")) / 100.0
    raise KeyError(row_id)


def _label_of(inv: Mapping[str, Any], row_id: str) -> str:
    for row in inv["rows"]:
        if row["id"] == row_id:
            return str(row.get("label") or row_id)
    labels = {
        "noisy": "Noisy input",
        "mppca": "MP-PCA",
        "p2s": "Patch2Self (exact OLS)",
        "mds2s": "MD-S2S (Conv2D)",
    }
    for prefix, label in labels.items():
        if row_id.startswith(prefix):
            extra = " MC-dropout" if row_id.endswith("_mcdropout") else ""
            return f"{label}{extra}"
    return row_id


def _p2s_metrics_dir(root: Path, sigma: float, results: Optional[Path] = None) -> Path:
    leaf = None
    for key, name in P2S_SIGMA_DIR.items():
        if math.isclose(float(sigma), float(key)):
            leaf = name
            break
    if leaf is None:
        raise ValueError(f"p2s sigma {sigma} not in {PAPER_SIGMAS}")
    if results is not None:
        versioned = results / "p2s" / f"noise_sigma_{leaf}"
        if (versioned / "dti_metrics.json").is_file():
            return versioned
    return (
        root
        / "src"
        / "p2s"
        / "metrics"
        / "dbrain"
        / "bvalue_2500"
        / f"noise_sigma_{leaf}"
        / "backend_exact_ols"
    )


def load_mds2s_row(results: Path, row_id: str, *, root: Path) -> dict:
    run_dir = results / "mds2s" / row_id
    missing = [
        name
        for name in ("image_metrics.json", "dti_metrics.json", "run_manifest.json")
        if not (run_dir / name).is_file()
    ]
    if missing:
        raise ValueError(f"{row_id}: missing {missing}")
    image = _read_json(run_dir / "image_metrics.json")
    dti = _read_json(run_dir / "dti_metrics.json")
    manifest = _read_json(run_dir / "run_manifest.json")
    seed = manifest.get("seed")
    if seed is None:
        raise ValueError(f"{row_id}: missing seed in run_manifest.json")
    sigma = _sigma_of({"rows": []}, row_id)
    return row_from_run(
        row_id,
        sigma,
        image,
        dti,
        noise_seed=int(seed),
        label=_label_of({"rows": []}, row_id),
        source=_sources(
            root,
            *(
                run_dir / name
                for name in (
                    "image_metrics.json",
                    "dti_metrics.json",
                    "run_manifest.json",
                )
            ),
        ),
        hardware=manifest.get("hardware"),
    )


def load_neural_row(
    entry: Mapping[str, Any], inv: Mapping[str, Any], *, source: str = ""
) -> dict:
    row_id = str(entry["job_id"])
    seed = (entry.get("train_config") or {}).get("noise_seed")
    if seed is None:
        raise ValueError(f"{row_id}: missing train_config.noise_seed")
    return row_from_run(
        row_id,
        _sigma_of(inv, row_id),
        entry["image_metrics"],
        entry["dti_metrics"],
        noise_seed=int(seed),
        label=_label_of(inv, row_id),
        source=source,
        control=entry.get("control_metrics"),
        hardware=entry.get("hardware"),
    )


def load_baseline_row(
    row_id: str,
    *,
    image_rows: Mapping[str, Mapping[str, str]],
    dti_rows: Mapping[str, Mapping[str, str]],
    root: Path,
    inv: Mapping[str, Any],
    image_path: Path,
    dti_path: Path,
    results: Optional[Path] = None,
) -> dict:
    if row_id not in image_rows:
        raise ValueError(f"{row_id}: missing image_v2 row")
    image_csv = image_rows[row_id]
    image = _image_from_csv(image_csv)
    sigma = float(image_csv["sigma"])
    seed = NOISE_SEED
    sources = [image_path]
    if row_id.startswith("noisy_"):
        dti = _dti_from_mapping(image_csv, md_key="md_mae_mm2_s")
    elif row_id in dti_rows and dti_rows[row_id].get("fa_mae"):
        dti = _dti_from_mapping(dti_rows[row_id], md_key="md_mae_mm2_s")
        sources.append(dti_path)
    elif row_id.startswith("p2s_"):
        metrics_dir = _p2s_metrics_dir(root, sigma, results=results)
        dti_json = _read_json(metrics_dir / "dti_metrics.json")
        sources.append(metrics_dir / "dti_metrics.json")
        manifest = metrics_dir / "run_manifest.json"
        if manifest.is_file():
            sources.append(manifest)
            payload = _read_json(manifest)
            if payload.get("seed") is not None:
                seed = int(payload["seed"])
        dti = dti_json
    else:
        raise ValueError(f"{row_id}: missing DTI metrics")
    return row_from_run(
        row_id,
        sigma,
        image,
        dti,
        noise_seed=seed,
        label=str(image_csv.get("label") or _label_of(inv, row_id)),
        source=_sources(root, *sources),
    )


def check_id_set(got: Iterable[str], expected: Sequence[str]) -> None:
    got_set, want = set(got), set(expected)
    missing, extra = sorted(want - got_set), sorted(got_set - want)
    if missing or extra:
        raise ValueError(f"table_id_mismatch missing={missing} extra={extra}")


def build_table(
    *,
    results: Path,
    root: Path,
    inventory: Optional[Path] = None,
    image_csv: Optional[Path] = None,
    dti_csv: Optional[Path] = None,
) -> List[dict]:
    inv = load_inventory(inventory or (root / INVENTORY))
    infer_path = results / "infer_registry.jsonl"
    retrain_path = results / "retrain_registry.jsonl"
    infer = last_success(infer_path)
    retrain = last_success(retrain_path)
    if infer.keys() & retrain.keys():
        raise ValueError(
            f"duplicate registry IDs: {sorted(infer.keys() & retrain.keys())}"
        )
    neural = {**infer, **retrain}
    image_path = image_csv or _baseline_csv(
        results, root, "dbrain_image_rows.csv", "tmp/image_v2"
    )
    dti_path = dti_csv or _baseline_csv(
        results, root, "dbrain_dti_rows.csv", "tmp/dti_v2"
    )
    image_rows, dti_rows = _csv_rows(image_path), _csv_rows(dti_path)
    rows: List[dict] = []
    for row_id in neural_ids(inv):
        if row_id not in neural:
            raise ValueError(f"{row_id}: missing registry row")
        source = _sources(root, infer_path if row_id in infer else retrain_path)
        rows.append(load_neural_row(neural[row_id], inv, source=source))
    extra_neural = sorted(set(neural) - set(neural_ids(inv)))
    if extra_neural:
        raise ValueError(f"table_id_mismatch missing=[] extra={extra_neural}")
    for row_id in mds2s_ids():
        rows.append(load_mds2s_row(results, row_id, root=root))
    for row_id in baseline_ids():
        rows.append(
            load_baseline_row(
                row_id,
                image_rows=image_rows,
                dti_rows=dti_rows,
                root=root,
                inv=inv,
                image_path=image_path,
                dti_path=dti_path,
                results=results,
            )
        )
    check_id_set((row["id"] for row in rows), expected_ids(inv))
    return rows


SEED_TABLE = "seed_replicates.csv"
SEED_FIELDS = (
    "backbone",
    "seed",
    "rgs_psnr_roi",
    "seq_psnr_roi",
    "gain",
    "gpu_name",
    "source",
)
SEED_PAIRS = (
    ("DRCNet", "drcnet_rgs_k16_s010", "drcnet_seq_k16"),
    ("Restormer", "restormer_rgs_k16_s010", "restormer_seq_k16"),
)


def _clip_psnr_roi(entry: Mapping[str, Any]) -> float:
    return float(entry["image_metrics"]["variants"]["clip"]["roi"]["psnr"])


def build_seed_replicates(results: Path, *, root: Path) -> list[dict]:
    """Three-seed RGS-minus-sequential PSNR-ROI table. Seed 91021 comes from the main CSV."""
    table = {
        row["id"]: row
        for row in csv.DictReader((results / TABLE_NAME).open(encoding="utf-8"))
    }
    registry_path = results / "seed_registry.jsonl"
    registry = load_registry(registry_path)
    rows = []
    for backbone, rgs_id, seq_id in SEED_PAIRS:
        rgs = float(table[rgs_id]["psnr_roi"])
        seq = float(table[seq_id]["psnr_roi"])
        rows.append(
            {
                "backbone": backbone,
                "seed": str(NOISE_SEED),
                "rgs_psnr_roi": rgs,
                "seq_psnr_roi": seq,
                "gain": rgs - seq,
                "gpu_name": table[rgs_id].get("gpu_name", ""),
                "source": str((results / TABLE_NAME).relative_to(root)),
            }
        )
        for seed in REPLICATE_SEEDS:
            rgs_job = f"{rgs_id}_seed{seed}"
            seq_job = f"{seq_id}_seed{seed}"
            if rgs_job not in registry or seq_job not in registry:
                raise ValueError(f"seed_registry_missing {rgs_job} or {seq_job}")
            rgs = _clip_psnr_roi(registry[rgs_job])
            seq = _clip_psnr_roi(registry[seq_job])
            rows.append(
                {
                    "backbone": backbone,
                    "seed": str(seed),
                    "rgs_psnr_roi": rgs,
                    "seq_psnr_roi": seq,
                    "gain": rgs - seq,
                    "gpu_name": (registry[rgs_job].get("hardware") or {}).get(
                        "gpu_name", ""
                    ),
                    "source": str(registry_path.relative_to(root)),
                }
            )
    return rows


def write_seed_replicates(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SEED_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_table(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    results = args.results if args.results.is_absolute() else (root / args.results)
    if args.seeds:
        rows = build_seed_replicates(results, root=root)
        out = args.out or (results / SEED_TABLE)
        write_seed_replicates(rows, out)
        print(json.dumps({"rows": len(rows), "csv": str(out)}, indent=2))
        return
    rows = build_table(results=results, root=root)
    out = args.out or (results / TABLE_NAME)
    write_table(rows, out)
    print(json.dumps({"rows": len(rows), "csv": str(out)}, indent=2))


if __name__ == "__main__":
    main()
