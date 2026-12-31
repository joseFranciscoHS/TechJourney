"""Read-only gates for the Tier 0b Lightning waves.

Each stage writes ``<out>/gates/<stage>.json`` and returns exit code 1 when any
check is FAIL. ``status`` never fails: it reports driver progress so a new
session can resume without re-running finished jobs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import subprocess
import tarfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from skimage.metrics import structural_similarity

from mds2s.evaluation import NATIVE_NPY
from paper_eval.dbrain_dti_rows import (
    array_dwi_native01,
    load_inventory,
    load_reference,
)
from paper_eval.dbrain_image_rows import load_arm_dwi01, noisy_dwi01
from paper_eval.dti_metrics import DTI_PROTOCOL_VERSION
from paper_eval.paper_tables import DIMENSIONS  # rows of tab:3d_vs_2d
from paper_eval.tier0b_batch import (
    EXPECTED_PASSES,
    INVENTORY,
    MDS2S_SIGMAS,
    NOISE_SEED,
    REPLICATE_SEEDS,
    SMOKE_ROWS,
    array_path,
    build_wave,
    load_manifest_jobs,
    mds2s_id,
)
from utils.eval_protocol import IMAGE_PROTOCOL_VERSION, SSIM_WINDOW, compute_roi_mask
from utils.metrics import _bbox_3d
from utils.sequential_windows import is_stale_sequential

ROI_VOXELS = 506452
ANCHOR_ROWS = ("drcnet_rgs_k16_s010",)
BAND_DB = 3.0
# TODO: tech debt — pre-fix PSNR-ROI (rescale, mixed N_p, unclamped sequential); a sanity band only.
LEGACY_PSNR_ROI = {
    "drcnet_rgs_k16_s010": 26.93,
    "restormer_rgs_k16_s010": 23.43,
    "drcnet_seq_k16": 23.60,
    "restormer_seq_k16": 21.64,
    "drcnet_spatial_only": 24.47,
    "drcnet_rgs_k5": 26.46,
    "drcnet_rgs_k10": 26.46,
    "drcnet_rgs_k24": 26.92,
    "drcnet_rgs_k30": 26.36,
    "restormer_rgs_k5": 25.88,
    "restormer_rgs_k10": 26.60,
    "restormer_rgs_k24": 25.83,
    "restormer_rgs_k30": 25.50,
    "plain_cnn_2d_k16": 27.11,
    "res_cnn_2d_k16": 26.44,
    "restormer_2d_k16": 25.25,
    "restormer3d_large_k16": 25.94,
    "drcnet_rgs_k16_s005": 29.76,
    "drcnet_rgs_k16_s015": 25.11,
    "drcnet_rgs_k16_s020": 23.52,
    "restormer_rgs_k16_s005": 27.19,
    "restormer_rgs_k16_s015": 24.63,
    "restormer_rgs_k16_s020": 23.02,
    "drcnet_film_k16": 26.24,
    "restormer_film_k16": 22.69,
}
NOISY_PSNR_ROI_CLIP = {0.05: 26.01, 0.10: 20.01, 0.15: 16.57, 0.20: 14.17}
NOISY_FA_MAE = {0.05: 0.0237, 0.10: 0.0464, 0.15: 0.0667, 0.20: 0.0848}
SUPERVISED_PAIRS = {
    "drcnet_supervised_s010": "drcnet_rgs_k16_s010",
    "restormer_supervised_s010": "restormer_rgs_k16_s010",
}
TWOD_ROWS = ("res_cnn_2d_k16", "restormer_2d_k16")
COPY_ATOL = 1e-6
# TODO: tech debt — retrain checkpoint layout under retrain_root not asserted, only fingerprint presence.
FINGERPRINT = "train_fingerprint.json"


@dataclass(frozen=True)
class Check:
    row: str
    name: str
    level: str
    detail: str


def _lookup(table: Dict[float, float], sigma: float) -> float:
    for key, value in table.items():
        if math.isclose(float(sigma), float(key)):
            return float(value)
    raise KeyError(sigma)


def load_registry(path: Path) -> Dict[str, dict]:
    """Last line per job_id wins; retries append, they never rewrite."""
    last: Dict[str, dict] = {}
    if not path.is_file():
        return last
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        last[str(entry["job_id"])] = entry
    return last


def registry_hours(path: Path) -> tuple[float, float]:
    """Return (success_hours, failed_attempt_hours) from every registry line."""
    grouped: Dict[str, List[dict]] = defaultdict(list)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                grouped[str(entry.get("job_id"))].append(entry)
    success = 0.0
    failed = 0.0
    for entries in grouped.values():
        for earlier in entries[:-1]:
            failed += float(earlier.get("duration_s") or 0.0)
        last = entries[-1]
        duration = float(last.get("duration_s") or 0.0)
        if last.get("status") == "success":
            success += duration
        else:
            failed += duration
    return success / 3600.0, failed / 3600.0


def expected_passes(entry: dict) -> int:
    """Same rule as ``tier0b_batch.passes_per_volume``, from registry fields."""
    inf = entry["inference_config"]
    mode = entry["sampling_mode"]
    # Restormer and the 2D writers omit this key. Their rows are hybrid.
    objective = str(entry.get("objective_mode") or "hybrid").lower()
    if mode == "sequential" or objective == "spatial":
        return int(inf["n_preds"])
    if objective == "angular":
        return int(inf["n_context_samples"])
    return int(inf["n_context_samples"]) * int(inf["n_preds"])


def _base_id(job_id: str) -> str:
    job_id = job_id.removesuffix("__smoke")
    if "_seed" in job_id:
        base, suffix = job_id.rsplit("_seed", 1)
        if suffix.isdigit():
            return base
    return job_id


def seed_from_job_id(job_id: str) -> int:
    """Training seed encoded in ``{row}_seed{seed}``."""
    base = _base_id(job_id)
    suffix = job_id[len(base) :]
    if not suffix.startswith("_seed") or not suffix[5:].isdigit():
        raise ValueError(f"seed_job_id {job_id}")
    return int(suffix[5:])


def check_seed_settings(entry: dict, job_id: str) -> List[Check]:
    """FAIL if a replicate moved the noise or inference seed, or kept 91021."""
    checks: List[Check] = []
    want = seed_from_job_id(job_id)
    train_seed = (entry.get("train_config") or {}).get("seed")
    if train_seed != want:
        checks.append(Check(job_id, "train_seed", "FAIL", f"{train_seed} != {want}"))
    infer_seed = (entry.get("inference_config") or {}).get("seed")
    if infer_seed != NOISE_SEED:
        checks.append(
            Check(job_id, "inference_seed", "FAIL", f"{infer_seed} != {NOISE_SEED}")
        )
    variant = entry.get("variant_segment")
    if variant != f"_var_seed{want}":
        checks.append(Check(job_id, "variant_segment", "FAIL", str(variant)))
    return checks


def check_driver_jobs(state: dict, expected_ids: Sequence[str]) -> List[Check]:
    jobs = state.get("jobs") or {}
    checks: List[Check] = []
    for job_id in expected_ids:
        status = (jobs.get(job_id) or {}).get("status")
        if status != "succeeded":
            checks.append(Check(job_id, "driver_status", "FAIL", f"status={status}"))
        else:
            checks.append(Check(job_id, "driver_status", "PASS", status))
    return checks


def check_hybrid_entry(
    entry: dict,
    row: dict,
    *,
    smoke: bool,
    inventory_ckpt: Optional[Path],
    roi_voxels: int,
) -> List[Check]:
    """FAIL protocol, passes, seed, checkpoint, window, and the anchor PSNR.

    WARN the legacy band and any non-anchor row at or below the noisy input.
    """
    job_id = str(entry["job_id"])
    base = _base_id(job_id)
    checks: List[Check] = []

    def add(name: str, level: str, detail: str) -> None:
        checks.append(Check(job_id, name, level, detail))

    if entry.get("status") != "success":
        add("status", "FAIL", str(entry.get("status")))
    image = entry.get("image_metrics") or {}
    dti = entry.get("dti_metrics") or {}
    if image.get("image_protocol_version") != IMAGE_PROTOCOL_VERSION:
        add("image_protocol", "FAIL", str(image.get("image_protocol_version")))
    if dti.get("dti_protocol_version") != DTI_PROTOCOL_VERSION:
        add("dti_protocol", "FAIL", str(dti.get("dti_protocol_version")))
    image_roi = image.get("roi_voxels")
    dti_roi = dti.get("dti_roi_voxels")
    if image_roi != roi_voxels or dti_roi != roi_voxels:
        add(
            "roi_voxels",
            "FAIL",
            f"image={image_roi} dti={dti_roi} expected={roi_voxels}",
        )
    want = 1 if smoke else EXPECTED_PASSES
    got = expected_passes(entry)
    if got != want:
        add("passes", "FAIL", f"{got} != {want}")
    if smoke:
        inf = entry.get("inference_config") or {}
        n_ctx = int(inf.get("n_context_samples", -1))
        n_preds = int(inf.get("n_preds", -1))
        if n_ctx != 1 or n_preds != 1:
            add("smoke_passes", "FAIL", f"n_context_samples={n_ctx} n_preds={n_preds}")
    noise = (entry.get("train_config") or {}).get("noise_seed")
    if noise != NOISE_SEED:
        add("noise_seed", "FAIL", str(noise))
    if inventory_ckpt is not None:
        got_path = (entry.get("checkpoint") or {}).get("path")
        same = (
            got_path is not None
            and Path(got_path).resolve() == Path(inventory_ckpt).resolve()
        )
        if not same:
            add("checkpoint", "FAIL", str(got_path))
    sampling = entry.get("sampling_mode")
    policy = (entry.get("sampling_config") or {}).get("window_policy")
    if is_stale_sequential(sampling, policy):
        add("window_policy", "FAIL", str(policy))
    if not smoke and base in TWOD_ROWS:
        inf = entry.get("inference_config") or {}
        n_ctx = int(inf.get("n_context_samples", -1))
        n_preds = int(inf.get("n_preds", -1))
        if n_ctx != 16 or n_preds != 12:
            add("twod_passes", "FAIL", f"n_context_samples={n_ctx} n_preds={n_preds}")
    if base in SUPERVISED_PAIRS and not smoke:
        inf = entry.get("inference_config") or {}
        train = entry.get("train_config") or {}
        # Supervised training uses an all-ones mask and the clean target; train.mask_p is unused.
        if entry.get("regime") != "supervised" or float(inf.get("mask_p", -1)) != 0.0:
            add(
                "supervised_setup",
                "FAIL",
                f"regime={entry.get('regime')} infer_mask_p={inf.get('mask_p')} train_mask_p_unused={train.get('mask_p')}",
            )
        n_ctx = int(inf.get("n_context_samples", -1))
        n_preds = int(inf.get("n_preds", -1))
        if n_ctx != EXPECTED_PASSES or n_preds != 1:
            add(
                "supervised_passes",
                "FAIL",
                f"n_context_samples={n_ctx} n_preds={n_preds}",
            )
    psnr = (entry.get("quality_metrics_roi") or {}).get("psnr")
    if psnr is None:
        add("psnr_roi", "FAIL", "missing")
    else:
        psnr_f = float(psnr)
        noisy = _lookup(NOISY_PSNR_ROI_CLIP, float(row["sigma"]))
        if base in ANCHOR_ROWS and psnr_f <= noisy:
            add("anchor_psnr", "FAIL", f"{psnr_f} <= {noisy}")
        elif base not in ANCHOR_ROWS and psnr_f <= noisy:
            add("below_noisy", "WARN", f"{psnr_f} <= {noisy}")
        legacy = LEGACY_PSNR_ROI.get(base)
        if legacy is not None and abs(psnr_f - legacy) > BAND_DB:
            add("legacy_band", "WARN", f"{psnr_f} vs {legacy}")
        seq_floor = LEGACY_PSNR_ROI.get("drcnet_seq_k16")
        if base == "drcnet_seq_k16" and seq_floor is not None and psnr_f <= seq_floor:
            add("seq_floor", "WARN", f"{psnr_f} <= {seq_floor}")
    if not any(item.level in {"FAIL", "WARN"} for item in checks):
        add("hybrid", "PASS", "ok")
    return checks


def check_supervised_gap(
    supervised_id: str, sup_psnr: float, self_psnr: float
) -> List[Check]:
    if float(sup_psnr) < float(self_psnr):
        return [
            Check(
                supervised_id,
                "supervised_gap",
                "WARN",
                f"{sup_psnr} < {self_psnr}",
            )
        ]
    return [
        Check(supervised_id, "supervised_gap", "PASS", f"{sup_psnr} >= {self_psnr}")
    ]


def check_mds2s(out_root: Path, state: dict, sigma: float) -> List[Check]:
    job_id = mds2s_id(sigma)
    checks = check_driver_jobs(state, [job_id])
    arr = array_path(out_root, job_id)
    native = arr.parent / NATIVE_NPY
    if not arr.is_file():
        checks.append(Check(job_id, "array", "FAIL", str(arr)))
    else:
        checks.append(Check(job_id, "array", "PASS", str(arr)))
    if not native.is_file():
        checks.append(Check(job_id, "native_array", "FAIL", str(native)))
    else:
        checks.append(Check(job_id, "native_array", "PASS", str(native)))
    return checks


# TODO: tech debt — 3 dB direction threshold is empirical (known arms spread about 1 dB)
DIRECTION_DROP_DB = 3.0
LIGHTNING_L4_ROOT = Path("/teamspace/jobs/tier0b-l4-d13d/TechJourney/DWMRI/tmp/tier0b")
MPPCA_SIGMA_DIR = {0.05: "050", 0.10: "100", 0.15: "150", 0.20: "200"}
P2S_SIGMA_DIR = {0.05: "0.05", 0.10: "0.1", 0.15: "0.15", 0.20: "0.2"}
TABLE_NAME = "dbrain_v2_table.csv"


def check_directions(dwi01, gt01, roi, *, row, max_drop_db=DIRECTION_DROP_DB):
    """Compare directions with each other; the DIPY copy scored 16.66 against 25.5 dB."""
    checks = [
        Check(row, "duplicate_volume", "FAIL", f"{g - 1}=={g}")
        for g in range(1, dwi01.shape[-1])
        if np.array_equal(dwi01[..., g], dwi01[..., g - 1])
    ]
    mse = [
        np.mean(
            (np.clip(dwi01[..., g][roi], 0, 1) - gt01[..., g][roi]) ** 2,
            dtype=np.float64,
        )
        for g in range(dwi01.shape[-1])
    ]
    psnr = -10 * np.log10(mse)
    checks += [
        Check(row, "direction_outlier", "FAIL", f"{g}: {psnr[g]:.2f} dB")
        for g in np.flatnonzero(psnr < np.median(psnr) - max_drop_db)
    ]
    detail = f"{psnr.min():.2f}..{psnr.max():.2f} dB"
    return checks or [Check(row, "directions", "PASS", detail)]


def nonpositive_share(dwi01, md_error, roi):
    """Voxels whose tensor fit saw a DWI <= 0, and their share of the MD error."""
    bad = (dwi01.min(axis=-1) <= 0) & roi
    return int(bad.sum()), float(md_error[bad].sum() / md_error[roi].sum())


def md_error_map(dwi01, ref):
    """Absolute MD error versus the clean tensor fit, canonical protocol."""
    from paper_eval.dti_metrics import assemble_canonical_dti_stack, compute_dti_maps

    den_phys, gt_phys = assemble_canonical_dti_stack(
        dwi01, ref.gt_full01, ref.norm_params, nb0=ref.nb0
    )
    take = int(ref.nb0) + int(dwi01.shape[-1])
    den = compute_dti_maps(den_phys, ref.bvals[:take], ref.bvecs[:take])
    gt = compute_dti_maps(gt_phys, ref.bvals[:take], ref.bvecs[:take])
    return np.abs(den["md"] - gt["md"])


def check_array(path: Path, ref, *, row: str) -> List[Check]:
    """FAIL if missing, wrong shape, non-finite, or b0 are not the clean GT."""
    if not path.is_file():
        return [Check(row, "array_missing", "FAIL", str(path))]
    vol = np.load(path)
    checks: List[Check] = []
    if vol.shape != ref.gt_full01.shape:
        checks.append(
            Check(row, "array_shape", "FAIL", f"{vol.shape} != {ref.gt_full01.shape}")
        )
    if not np.isfinite(vol).all():
        checks.append(Check(row, "array_finite", "FAIL", "non-finite values"))
    if vol.shape == ref.gt_full01.shape and np.isfinite(vol).all():
        try:
            dwi01 = array_dwi_native01(path, ref)
        except ValueError as exc:
            checks.append(Check(row, "array_b0", "FAIL", str(exc)))
        else:
            gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
            roi = compute_roi_mask(gt01, ref.roi_threshold)
            checks.extend(check_directions(dwi01, gt01, roi, row=row))
    if not checks:
        checks.append(Check(row, "array", "PASS", str(path)))
    del vol
    return checks


def copied_volume_indices(arm_dwi: np.ndarray, noisy_dwi: np.ndarray) -> List[int]:
    """Volume indices whose max absolute difference from the noisy input is tiny."""
    if arm_dwi.shape != noisy_dwi.shape:
        raise ValueError(f"copy_shape_mismatch {arm_dwi.shape} != {noisy_dwi.shape}")
    copied = []
    for index in range(arm_dwi.shape[-1]):
        delta = np.max(np.abs(arm_dwi[..., index] - noisy_dwi[..., index]))
        if float(delta) <= COPY_ATOL:
            copied.append(index)
    return copied


def check_tgz(path: Path, *, row: str = "tgz") -> List[Check]:
    if not path.is_file():
        return [Check(row, "tgz_missing", "FAIL", str(path))]
    with tarfile.open(path, "r:gz") as tar:
        banned = [
            name
            for name in tar.getnames()
            if name.endswith(".npy") or name.endswith(".nii.gz")
        ]
    if banned:
        return [Check(row, "tgz_arrays", "FAIL", ",".join(banned[:5]))]
    return [Check(row, "tgz_arrays", "PASS", "no arrays")]


def check_fingerprints(retrain_root: Path) -> List[Check]:
    if not retrain_root.is_dir():
        return [Check("retrain", "fingerprint", "FAIL", f"missing {retrain_root}")]
    found = list(retrain_root.rglob(FINGERPRINT))
    if not found:
        return [Check("retrain", "fingerprint", "FAIL", f"no {FINGERPRINT}")]
    return [Check("retrain", "fingerprint", "PASS", str(len(found)))]


def _counts(checks: Iterable[Check]) -> Dict[str, int]:
    counts = Counter(item.level for item in checks)
    return {"PASS": counts["PASS"], "WARN": counts["WARN"], "FAIL": counts["FAIL"]}


def _git_head(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _load_state(path: Path) -> dict:
    if not path.is_file():
        return {"jobs": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _wave_jobs(root: Path, wave: str) -> List[dict]:
    inv = load_inventory(root / INVENTORY)
    jobs = load_manifest_jobs(root / "experiments" / "paper_manifest_final.yaml")
    return build_wave(
        wave,
        inv,
        jobs,
        data_root=root,
        out_root=root / "tmp" / "tier0b_gate_probe" / wave,
        exp_id=f"tier0b_{wave}",
        src_root=root / "src",
        require_checkpoints=False,
    )


def _rows_by_id(root: Path) -> Dict[str, dict]:
    inv = load_inventory(root / INVENTORY)
    return {row["id"]: row for row in inv["rows"]}


def _inventory_ckpt(root: Path, row: dict) -> Optional[Path]:
    rel = row.get("checkpoint")
    if not rel:
        return None
    return (root / rel / "best_loss_checkpoint.pth").resolve()


def _try_reference(root: Path):
    inv = load_inventory(root / INVENTORY)
    try:
        return load_reference(inv["reference"], root), inv, None
    except (OSError, ValueError) as exc:
        return None, inv, str(exc)


def _hybrid_checks_for_wave(
    root: Path, out: Path, wave: str, *, smoke: bool
) -> List[Check]:
    checks: List[Check] = []
    try:
        emitted = _wave_jobs(root, wave)
    except (OSError, ValueError, FileNotFoundError) as exc:
        return [Check(wave, "wave_build", "FAIL", str(exc))]
    state = _load_state(out / wave / "driver_state.json")
    checks.extend(check_driver_jobs(state, [job["id"] for job in emitted]))
    registry = load_registry(out / wave / "registry.jsonl")
    rows = _rows_by_id(root)
    inv = load_inventory(root / INVENTORY)
    roi = int(inv["reference"]["roi_voxels"])
    if roi != ROI_VOXELS:
        checks.append(
            Check("reference", "roi_constant", "FAIL", f"{roi} != {ROI_VOXELS}")
        )
    for job in emitted:
        job_id = job["id"]
        if job_id.startswith("mds2s_"):
            continue
        entry = registry.get(job_id)
        if entry is None:
            checks.append(Check(job_id, "registry", "FAIL", "missing registry line"))
            continue
        base = _base_id(job_id)
        row = rows[base]
        checks.extend(
            check_hybrid_entry(
                entry,
                row,
                smoke=smoke,
                inventory_ckpt=_inventory_ckpt(root, row),
                roi_voxels=roi,
            )
        )
    return checks


def _mds2s_ids() -> List[str]:
    ids = [mds2s_id(sigma) for sigma in MDS2S_SIGMAS]
    ids.append(mds2s_id(0.1) + "_mcdropout")
    return ids


def _array_checks(root: Path, paths: Sequence[Path], row: str) -> List[Check]:
    ref, _inv, error = _try_reference(root)
    if ref is None:
        return [Check(row, "reference", "FAIL", str(error))]
    checks: List[Check] = []
    for path in paths:
        checks.extend(check_array(path, ref, row=row))
        gc.collect()
    return checks


def build_status(root: Path, out: Path) -> dict:
    waves = {}
    for wave in ("smoke", "infer", "retrain"):
        state_path = out / wave / "driver_state.json"
        if not state_path.is_file():
            waves[wave] = "not_started"
            continue
        state = _load_state(state_path)
        waves[wave] = dict(
            Counter(
                (entry.get("status") or "pending")
                for entry in (state.get("jobs") or {}).values()
            )
        )
    gate_dir = out / "gates"
    gates = (
        sorted(path.name for path in gate_dir.glob("*.json"))
        if gate_dir.is_dir()
        else []
    )
    return _payload("status", root, [], extra={"waves": waves, "gate_files": gates})


def build_smoke(root: Path, out: Path) -> dict:
    checks = _hybrid_checks_for_wave(root, out, "smoke", smoke=True)
    for row_id in SMOKE_ROWS:
        job_id = f"{row_id}__smoke"
        checks.extend(_array_checks(root, [array_path(out / "smoke", job_id)], job_id))
    return _payload("smoke", root, checks, registry=out / "smoke" / "registry.jsonl")


def build_infer(root: Path, out: Path) -> dict:
    checks = _hybrid_checks_for_wave(root, out, "infer", smoke=False)
    state = _load_state(out / "infer" / "driver_state.json")
    for sigma in MDS2S_SIGMAS:
        checks.extend(check_mds2s(out / "infer", state, sigma))
    dropout_id = mds2s_id(0.1) + "_mcdropout"
    checks.extend(check_driver_jobs(state, [dropout_id]))
    dropout = array_path(out / "infer", dropout_id)
    if not dropout.is_file() or not (dropout.parent / NATIVE_NPY).is_file():
        checks.append(Check(dropout_id, "array", "FAIL", str(dropout)))
    else:
        checks.append(Check(dropout_id, "array", "PASS", str(dropout)))
    return _payload("infer", root, checks, registry=out / "infer" / "registry.jsonl")


def build_seeds(root: Path, out: Path) -> dict:
    """Gate the eight seed-replicate trainings: protocol, seeds, arrays, directions."""
    checks: List[Check] = []
    try:
        emitted = _wave_jobs(root, "seeds")
    except (OSError, ValueError, FileNotFoundError) as exc:
        return _payload("seeds", root, [Check("seeds", "wave_build", "FAIL", str(exc))])
    if len(emitted) != 8:
        checks.append(Check("seeds", "job_count", "FAIL", str(len(emitted))))
    state = _load_state(out / "seeds" / "driver_state.json")
    checks.extend(check_driver_jobs(state, [job["id"] for job in emitted]))
    registry = load_registry(out / "seeds" / "registry.jsonl")
    rows = _rows_by_id(root)
    inv = load_inventory(root / INVENTORY)
    roi = int(inv["reference"]["roi_voxels"])
    if roi != ROI_VOXELS:
        checks.append(
            Check("reference", "roi_constant", "FAIL", f"{roi} != {ROI_VOXELS}")
        )
    for job in emitted:
        job_id = job["id"]
        entry = registry.get(job_id)
        if entry is None:
            checks.append(Check(job_id, "registry", "FAIL", "missing registry line"))
            continue
        base = _base_id(job_id)
        checks.extend(
            check_hybrid_entry(
                entry,
                rows[base],
                smoke=False,
                inventory_ckpt=None,
                roi_voxels=roi,
            )
        )
        checks.extend(check_seed_settings(entry, job_id))
        checks.extend(_array_checks(root, [array_path(out / "seeds", job_id)], job_id))
    return _payload("seeds", root, checks, registry=out / "seeds" / "registry.jsonl")


def build_retrain(root: Path, out: Path) -> dict:
    checks = _hybrid_checks_for_wave(root, out, "retrain", smoke=False)
    checks.extend(check_fingerprints(out / "retrain" / "retrain_root"))
    registry = load_registry(out / "retrain" / "registry.jsonl")
    infer_registry = load_registry(out / "infer" / "registry.jsonl")
    for supervised_id, self_id in SUPERVISED_PAIRS.items():
        sup = registry.get(supervised_id) or {}
        base = infer_registry.get(self_id) or {}
        sup_psnr = (sup.get("quality_metrics_roi") or {}).get("psnr")
        self_psnr = (base.get("quality_metrics_roi") or {}).get("psnr")
        if sup_psnr is None or self_psnr is None:
            checks.append(
                Check(supervised_id, "supervised_gap", "WARN", "missing psnr")
            )
        else:
            checks.extend(check_supervised_gap(supervised_id, sup_psnr, self_psnr))
    return _payload(
        "retrain", root, checks, registry=out / "retrain" / "registry.jsonl"
    )


def _read_csv(path: Path) -> List[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_post(root: Path, out: Path) -> dict:
    checks: List[Check] = []
    inv = load_inventory(root / INVENTORY)
    expected = [
        row["id"]
        for row in inv["rows"]
        if row["status"] in {"pending_lightning", "pending_retrain"}
    ]
    promoted_path = out / "promoted_rows.txt"
    promoted = []
    if promoted_path.is_file():
        promoted = [item for item in promoted_path.read_text().split(",") if item]
    else:
        checks.append(Check("promoted_rows", "promoted_rows", "FAIL", "missing"))
    if set(promoted) != set(expected):
        missing = sorted(set(expected) - set(promoted))
        extra = sorted(set(promoted) - set(expected))
        checks.append(
            Check(
                "promoted_rows",
                "promoted_rows",
                "FAIL",
                f"missing={missing} extra={extra}",
            )
        )
    else:
        checks.append(
            Check("promoted_rows", "promoted_rows", "PASS", str(len(promoted)))
        )
    image_ids = [mds2s_id(sigma) for sigma in MDS2S_SIGMAS]
    image_path = out / "promoted_image_rows.txt"
    image_rows = []
    if image_path.is_file():
        image_rows = [item for item in image_path.read_text().split(",") if item]
    if set(image_rows) != set(image_ids):
        checks.append(
            Check("promoted_image_rows", "promoted_image_rows", "FAIL", str(image_rows))
        )
    else:
        checks.append(
            Check(
                "promoted_image_rows",
                "promoted_image_rows",
                "PASS",
                str(len(image_rows)),
            )
        )
    csv_path = out / "dti_v2" / "dbrain_dti_rows.csv"
    by_id: Dict[str, dict] = {}
    if not csv_path.is_file():
        checks.append(Check("dti_csv", "dti_csv", "FAIL", str(csv_path)))
    else:
        by_id = {row["id"]: row for row in _read_csv(csv_path)}
        for row_id in expected:
            record = by_id.get(row_id)
            if record is None:
                checks.append(Check(row_id, "dti_row", "FAIL", "missing csv row"))
                continue
            roi = int(float(record["dti_roi_voxels"]))
            version = int(float(record["dti_protocol_version"]))
            corr_exp = float(record["noise_corr_expected"])
            corr_alt = float(record["noise_corr_alt"])
            if (
                roi != ROI_VOXELS
                or version != DTI_PROTOCOL_VERSION
                or not corr_exp > corr_alt
            ):
                checks.append(
                    Check(
                        row_id,
                        "dti_row",
                        "FAIL",
                        f"roi={roi} version={version} corr={corr_exp}<={corr_alt}",
                    )
                )
            else:
                checks.append(Check(row_id, "dti_row", "PASS", "roi, protocol, noise"))
            sigma = float(record["sigma"])
            fa = record.get("fa_mae")
            if fa not in (None, ""):
                fa_f = float(fa)
                noisy_fa = _lookup(NOISY_FA_MAE, sigma)
                if fa_f > noisy_fa:
                    checks.append(
                        Check(row_id, "fa_vs_noisy", "WARN", f"{fa_f} > {noisy_fa}")
                    )
    ref, _inv, error = _try_reference(root)
    if ref is None:
        checks.append(Check("reference", "reference", "FAIL", str(error)))
    else:
        from paper_eval.dbrain_image_rows import noisy_dwi01

        noisy_by_sigma = {}
        for row_id in expected:
            path = None
            for wave in ("infer", "retrain"):
                candidate = array_path(out / wave, row_id)
                if candidate.is_file():
                    path = candidate
                    break
            if path is None:
                checks.append(Check(row_id, "array_missing", "FAIL", "no array"))
                continue
            checks.extend(check_array(path, ref, row=row_id))
            try:
                arm = array_dwi_native01(path, ref)
            except ValueError as exc:
                checks.append(Check(row_id, "array_native", "FAIL", str(exc)))
                continue
            sigma = float(_rows_by_id(root)[row_id]["sigma"])
            if sigma not in noisy_by_sigma:
                noisy_by_sigma[sigma] = noisy_dwi01(
                    ref,
                    sigma,
                    seed=NOISE_SEED,
                    noise_type=str(inv["reference"].get("noise_type", "rician")),
                )
            copied = copied_volume_indices(arm, noisy_by_sigma[sigma])
            if copied:
                checks.append(
                    Check(row_id, "copied_noisy", "FAIL", f"volumes={copied[:8]}")
                )
            del arm
            gc.collect()
    edge_path = out / "edge_report.json"
    if not edge_path.is_file():
        checks.append(Check("edge_report", "edge_report", "FAIL", "missing"))
    else:
        edge = json.loads(edge_path.read_text(encoding="utf-8"))
        if len(edge.get("pairs") or []) != 2 or "retrain_edge" not in edge:
            checks.append(
                Check(
                    "edge_report",
                    "edge_report",
                    "FAIL",
                    f"pairs={len(edge.get('pairs') or [])}",
                )
            )
        else:
            checks.append(Check("edge_report", "edge_report", "PASS", "2 pairs"))
    checks.extend(check_tgz(out / "tier0b_results.tgz"))
    image_csv = out / "image_v2" / "dbrain_image_rows.csv"
    if image_csv.is_file():
        for record in _read_csv(image_csv):
            if not str(record["id"]).startswith("mds2s_"):
                continue
            psnr = record.get("clip_psnr_roi")
            if psnr in (None, ""):
                continue
            noisy = _lookup(NOISY_PSNR_ROI_CLIP, float(record["sigma"]))
            if float(psnr) <= noisy:
                checks.append(
                    Check(
                        record["id"], "mds2s_below_noisy", "WARN", f"{psnr} <= {noisy}"
                    )
                )
    return _payload("post", root, checks)


def _sigma_leaf(sigma: float, table: dict) -> str:
    for key, name in table.items():
        if math.isclose(float(sigma), float(key)):
            return name
    raise KeyError(sigma)


def _table_rows(root: Path) -> List[dict]:
    path = root / "experiments" / "tier0b_results" / TABLE_NAME
    return _read_csv(path)


def _hybrid_array_candidates(root: Path, row_id: str) -> List[Path]:
    name = f"denoised_{row_id}.npy"
    return [
        root / "tmp" / "tier0b" / "edge_arrays" / row_id / name,
        root / "tmp" / "tier0b" / "infer" / "arrays" / row_id / name,
        root / "tmp" / "tier0b" / "retrain" / "arrays" / row_id / name,
        root / "tmp" / "tier0b" / "seeds" / "arrays" / row_id / name,
        LIGHTNING_L4_ROOT / "infer" / "arrays" / row_id / name,
        LIGHTNING_L4_ROOT / "retrain" / "arrays" / row_id / name,
    ]


def load_audit_dwi01(row_id: str, sigma: float, root: Path, ref, ref_cfg) -> np.ndarray:
    """Normalized DWIs on the paper crop for one of the 45 table rows."""
    if row_id.startswith("noisy_"):
        return noisy_dwi01(
            ref,
            sigma,
            seed=NOISE_SEED,
            noise_type=str(ref_cfg.get("noise_type", "rician")),
        )
    if row_id.startswith("mppca_"):
        leaf = _sigma_leaf(sigma, MPPCA_SIGMA_DIR)
        path = (
            root
            / "tmp"
            / "paper_final_k16_out"
            / "baselines"
            / "mppca"
            / f"dbrain_sigma_{leaf}"
            / "denoised_native.npy"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        return np.ascontiguousarray(np.load(path), dtype=np.float32)
    if row_id.startswith("p2s_"):
        leaf = _sigma_leaf(sigma, P2S_SIGMA_DIR)
        path = (
            root
            / "src"
            / "p2s"
            / "output"
            / "dbrain"
            / "bvalue_2500"
            / f"noise_sigma_{leaf}"
            / "backend_exact_ols"
            / "denoised_patch2self.nii.gz"
        )
        row = {
            "id": row_id,
            "source": {"kind": "nifti_fov01", "path": str(path.relative_to(root))},
        }
        return load_arm_dwi01(row, ref, root)
    if row_id.startswith("mds2s_"):
        candidates = [
            root / "tmp" / "tier0b" / "edge_arrays" / row_id / NATIVE_NPY,
            root / "tmp" / "tier0b" / "infer" / "arrays" / row_id / NATIVE_NPY,
            LIGHTNING_L4_ROOT / "infer" / "arrays" / row_id / NATIVE_NPY,
        ]
        path = next((item for item in candidates if item.is_file()), None)
        if path is None:
            raise FileNotFoundError(row_id)
        return np.ascontiguousarray(np.load(path), dtype=np.float32)
    path = next(
        (item for item in _hybrid_array_candidates(root, row_id) if item.is_file()),
        None,
    )
    if path is None:
        raise FileNotFoundError(row_id)
    return array_dwi_native01(path, ref)


def build_directions(root: Path, out: Path) -> dict:
    checks: List[Check] = []
    inv = load_inventory(root / INVENTORY)
    ref = load_reference(inv["reference"], root)
    gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
    roi = compute_roi_mask(gt01, ref.roi_threshold)
    rows_out = []
    for record in _table_rows(root):
        row_id = record["id"]
        sigma = float(record["sigma"])
        try:
            dwi01 = load_audit_dwi01(row_id, sigma, root, ref, inv["reference"])
        except (FileNotFoundError, ValueError) as exc:
            item = Check(row_id, "array_missing", "FAIL", str(exc))
            checks.append(item)
            rows_out.append({"id": row_id, "level": "FAIL", "checks": [asdict(item)]})
            continue
        row_checks = check_directions(dwi01, gt01, roi, row=row_id)
        checks.extend(row_checks)
        level = "FAIL" if any(item.level == "FAIL" for item in row_checks) else "PASS"
        rows_out.append(
            {
                "id": row_id,
                "level": level,
                "checks": [asdict(item) for item in row_checks],
            }
        )
        del dwi01
        gc.collect()
    report = {
        "n_rows": len(rows_out),
        "n_fail": sum(item["level"] == "FAIL" for item in rows_out),
        "rows": rows_out,
    }
    dest = out / "direction_audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return _payload("directions", root, checks, extra={"report": str(dest)})


BIAS_ARMS = (
    ("DRCNet", "rgs", "drcnet_rgs_k16_s010"),
    ("DRCNet", "sequential", "drcnet_seq_k16"),
    ("Restormer", "rgs", "restormer_rgs_k16_s010"),
    ("Restormer", "sequential", "restormer_seq_k16"),
)
BIAS_REFERENCES = (  # the noisy input goes first: its bias is the noise floor
    "noisy_s010",
    "p2s_s010",
    "mppca_s010",
    "mds2s_s010",
    "drcnet_supervised_s010",
)
BIAS_SIGMA = 0.10
PSNR_MATCH_DB = 1e-3
SSIM_BORDER = (SSIM_WINDOW - 1) // 2  # skimage drops this border before averaging
SSIM_MATCH = 5e-5  # the smallest published gain is 1.8e-3
# TODO: tech debt — noise floor measured on one noise draw and one sigma
BIAS_DEFINITION = (
    "bias is the mean of clip(pred)-clean over Omega_ROI^eval; "
    "bias_share is bias**2 / mse_roi; excess_bias is bias minus the noisy-input floor"
)
# TODO: tech debt — in-mask SSIM keeps windows that straddle the mask edge
SSIM_SPLIT_DEFINITION = (
    "ssim_roi is the published SSIM-ROI on the ROI bounding-box crop; "
    "ssim_in_mask and ssim_out_mask average the same SSIM map over voxels "
    "centered inside or outside Omega_ROI^eval; outside_mask_pct is the "
    "share of crop voxels outside the mask"
)


def seed_run_ids():
    """(backbone, sampling, seed, row_id) for the 12 K=16 runs."""
    for backbone, sampling, base in BIAS_ARMS:
        yield backbone, sampling, NOISE_SEED, base  # primary training seed
        for seed in REPLICATE_SEEDS:
            yield backbone, sampling, seed, f"{base}_seed{seed}"


def ssim_mask_split(dwi01, gt01, roi):
    """Published SSIM-ROI, split by voxels centered inside or outside the mask."""
    if dwi01.shape != gt01.shape or roi.shape != gt01.shape[:3]:
        raise ValueError(f"ssim_shape_mismatch {dwi01.shape} {gt01.shape} {roi.shape}")
    x0, x1, y0, y1, z0, z1 = _bbox_3d(roi)  # same crop as ssim_cropped
    crop = np.s_[x0:x1, y0:y1, z0:z1]
    clean = gt01[crop]
    arm = np.clip(dwi01[crop], 0.0, 1.0).astype(clean.dtype)
    _, smap = structural_similarity(
        clean,
        arm,
        data_range=float(clean.max() - clean.min()),
        channel_axis=3,
        full=True,
    )
    inner = (slice(SSIM_BORDER, -SSIM_BORDER),) * 3
    # The map keeps the volume axis; the published scalar averages it too.
    smap = smap[inner].mean(axis=-1)
    mask = roi[crop][inner]
    return {
        "ssim_crop": float(smap.mean()),
        "ssim_in_mask": float(smap[mask].mean()),
        "ssim_out_mask": float(smap[~mask].mean()),
        "n_in_mask": int(mask.sum()),
        "n_out_mask": int((~mask).sum()),
    }


def intensity_bias(dwi01, gt01, roi):
    """Signed mean ROI error after clip. MSE = bias**2 + variance of the error."""
    if dwi01.shape != gt01.shape or roi.shape != gt01.shape[:3]:
        raise ValueError(f"bias_shape_mismatch {dwi01.shape} {gt01.shape} {roi.shape}")
    clean = gt01[roi].astype(np.float64)  # (n_roi, n_directions)
    error = np.clip(dwi01[roi].astype(np.float64), 0.0, 1.0) - clean  # > 0: too bright
    mse, bias = float(np.mean(error**2)), float(error.mean())
    by_direction = error.mean(axis=0)
    return {
        "bias": bias,
        "bias_share": bias**2 / mse,
        "bias_direction_min": float(by_direction.min()),
        "bias_direction_max": float(by_direction.max()),
        "mse_roi": mse,
        "psnr_roi": float(10 * np.log10(clean.max() ** 2 / mse)),
    }


def published_metrics(row_id, table, registry):
    """Metrics already in the paper sources: main CSV, or registry for replicates."""
    if row_id in table:
        return {k: float(table[row_id][k]) for k in ("psnr_roi", "ssim_roi", "fa_mae")}
    entry = registry[row_id]
    roi = entry["image_metrics"]["variants"]["clip"]["roi"]  # never rescale_per_volume
    return {
        "psnr_roi": float(roi["psnr"]),
        "ssim_roi": float(roi["ssim"]),
        "fa_mae": float(entry["dti_metrics"]["fa_mae"]),
    }


def build_bias(root: Path, out: Path) -> dict:
    """ROI intensity bias for the 12 seed runs and five reference rows.

    Missing arrays raise FileNotFoundError and leave no partial report.
    """
    inv = load_inventory(root / INVENTORY)
    ref = load_reference(inv["reference"], root)
    gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
    roi = compute_roi_mask(gt01, ref.roi_threshold)
    table = {row["id"]: row for row in _table_rows(root)}
    registry = load_registry(
        root / "experiments" / "tier0b_results" / "seed_registry.jsonl"
    )
    checks: List[Check] = []

    def measure(row_id: str) -> dict:
        dwi01 = load_audit_dwi01(row_id, BIAS_SIGMA, root, ref, inv["reference"])
        got = intensity_bias(dwi01, gt01, roi)
        want = published_metrics(row_id, table, registry)
        gap = abs(got["psnr_roi"] - want["psnr_roi"])
        level = "PASS" if gap <= PSNR_MATCH_DB else "FAIL"
        checks.append(Check(row_id, "psnr_roi_matches", level, f"{gap:.2e} dB"))
        del dwi01
        gc.collect()
        return {"id": row_id, **got, **want}  # published values win

    references = [measure(row_id) for row_id in BIAS_REFERENCES]
    floor = references[0]["bias"]
    runs = [
        {"backbone": backbone, "sampling": sampling, "seed": seed, **measure(row_id)}
        for backbone, sampling, seed, row_id in seed_run_ids()
    ]
    for row in references + runs:
        row["excess_bias"] = row["bias"] - floor
    report = {
        "definition": BIAS_DEFINITION,
        "sigma": BIAS_SIGMA,
        "noise_seed": NOISE_SEED,
        "roi_voxels": int(roi.sum()),
        "noise_floor_bias": floor,
        "references": references,
        "runs": runs,
    }
    dest = out / "intensity_bias.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return _payload("bias", root, checks, extra={"report": str(dest)})


def build_ssimsplit(root: Path, out: Path) -> dict:
    """Split published SSIM-ROI for the 12 seed runs and the 6 architecture rows.

    Missing arrays raise FileNotFoundError and leave no partial report.
    """
    inv = load_inventory(root / INVENTORY)
    ref = load_reference(inv["reference"], root)
    gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
    roi = compute_roi_mask(gt01, ref.roi_threshold)
    table = {row["id"]: row for row in _table_rows(root)}
    registry = load_registry(
        root / "experiments" / "tier0b_results" / "seed_registry.jsonl"
    )
    checks: List[Check] = []
    measured: Dict[str, dict] = {}
    x0, x1, y0, y1, z0, z1 = _bbox_3d(roi)
    crop_mask = roi[x0:x1, y0:y1, z0:z1]
    outside_mask_pct = float(100.0 * (~crop_mask).mean())

    def measure(row_id: str) -> dict:
        if row_id in measured:  # two architecture rows are also seed runs
            return measured[row_id]
        dwi01 = load_audit_dwi01(row_id, BIAS_SIGMA, root, ref, inv["reference"])
        got = ssim_mask_split(dwi01, gt01, roi)
        want = published_metrics(row_id, table, registry)
        gap = abs(got["ssim_crop"] - want["ssim_roi"])
        level = "PASS" if gap <= SSIM_MATCH else "FAIL"
        checks.append(Check(row_id, "ssim_roi_matches", level, f"{gap:.2e}"))
        del dwi01
        gc.collect()
        measured[row_id] = {
            "id": row_id,
            "ssim_roi": want["ssim_roi"],  # published value wins
            "ssim_in_mask": got["ssim_in_mask"],
            "ssim_out_mask": got["ssim_out_mask"],
            "n_in_mask": got["n_in_mask"],
            "n_out_mask": got["n_out_mask"],
        }
        return measured[row_id]

    runs = [
        {
            "backbone": backbone,
            "sampling": sampling,
            "seed": seed,
            **measure(row_id),
        }
        for backbone, sampling, seed, row_id in seed_run_ids()
    ]
    architectures = [
        {"model": name, **measure(row_id)} for row_id, name, _ in DIMENSIONS
    ]
    report = {
        "definition": SSIM_SPLIT_DEFINITION,
        "sigma": BIAS_SIGMA,
        "noise_seed": NOISE_SEED,
        "roi_voxels": int(roi.sum()),
        "outside_mask_pct": outside_mask_pct,
        "runs": runs,
        "architectures": architectures,
    }
    dest = out / "ssim_mask_split.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return _payload("ssimsplit", root, checks, extra={"report": str(dest)})


def build_mdshare(root: Path, out: Path) -> dict:
    """MD error share of voxels with a native DWI <= 0, for MD-S2S and supervised Restormer."""
    inv = load_inventory(root / INVENTORY)
    ref = load_reference(inv["reference"], root)
    gt01 = np.asarray(ref.gt_full01[..., ref.nb0 :])
    roi = compute_roi_mask(gt01, ref.roi_threshold)
    rows = {}
    checks: List[Check] = []
    for row_id, sigma in (("mds2s_s010", 0.10), ("restormer_supervised_s010", 0.10)):
        try:
            dwi01 = load_audit_dwi01(row_id, sigma, root, ref, inv["reference"])
        except (FileNotFoundError, ValueError) as exc:
            item = Check(row_id, "array_missing", "FAIL", str(exc))
            checks.append(item)
            rows[row_id] = {"level": "FAIL", "detail": str(exc)}
            continue
        md_error = md_error_map(dwi01, ref)
        n_bad, share = nonpositive_share(dwi01, md_error, roi)
        rows[row_id] = {
            "n_nonpositive": n_bad,
            "roi_voxels": int(roi.sum()),
            "md_error_share": share,
            "md_mae": float(md_error[roi].mean()),
        }
        checks.append(
            Check(row_id, "md_share", "PASS", f"{n_bad} voxels, share={share:.4f}")
        )
        del dwi01, md_error
        gc.collect()
    dest = out / "md_nonpositive.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return _payload("mdshare", root, checks, extra={"report": str(dest)})


def _payload(
    stage: str,
    root: Path,
    checks: Sequence[Check],
    *,
    registry: Optional[Path] = None,
    extra: Optional[dict] = None,
) -> dict:
    success_h, failed_h = (0.0, 0.0) if registry is None else registry_hours(registry)
    flagged = sorted({item.row for item in checks if item.level in {"FAIL", "WARN"}})
    payload = {
        "stage": stage,
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": _git_head(root),
        "checks": [asdict(item) for item in checks],
        "counts": _counts(checks),
        "gpu_hours": success_h,
        "failed_attempt_hours": failed_h,
        "flagged_rows": flagged,
    }
    if extra:
        payload.update(extra)
    return payload


def _print_summary(payload: dict) -> None:
    counts = payload["counts"]
    flagged = ",".join(payload.get("flagged_rows") or []) or "-"
    print(
        f"{payload['stage']}: PASS={counts['PASS']} WARN={counts['WARN']} "
        f"FAIL={counts['FAIL']} gpu_hours={payload['gpu_hours']:.2f} "
        f"rows={flagged}"
    )


def run_gate(stage: str, root: Path, out: Path) -> dict:
    """Write ``out/gates/<stage>.json`` and return the payload."""
    root, out = root.resolve(), out.resolve()
    builders = {
        "status": build_status,
        "smoke": build_smoke,
        "infer": build_infer,
        "retrain": build_retrain,
        "seeds": build_seeds,
        "post": build_post,
        "directions": build_directions,
        "mdshare": build_mdshare,
        "bias": build_bias,
        "ssimsplit": build_ssimsplit,
    }
    payload = builders[stage](root, out)
    dest = out / "gates" / f"{stage}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _print_summary(payload)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "status",
            "smoke",
            "infer",
            "retrain",
            "seeds",
            "post",
            "directions",
            "mdshare",
            "bias",
            "ssimsplit",
        ),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("tmp/tier0b"))
    args = parser.parse_args(argv)
    payload = run_gate(args.stage, args.root, args.out)
    if args.stage != "status" and payload["counts"]["FAIL"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
