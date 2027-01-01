"""Tier 0b Lightning batch: driver manifests for the pending D-Brain rows.

Waves (each writes <out-root>/driver_manifest.yaml for experiments/driver.py):
  smoke    3 rows, 1 forward pass per volume; checks export, b0 assembly, registry
  infer    pending_lightning hybrid rows (--skip-train, inventory checkpoint) + MD-S2S
  retrain  pending_retrain rows into a fresh output root + MD-S2S sigmas without checkpoint
  promote  copies of both inventories with rows whose arrays exist marked ready

Usage (from DWMRI/):
  python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root tmp/tier0b/infer
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from mds2s.evaluation import NATIVE_NPY
from paper_eval.dbrain_dti_rows import load_inventory
from paper_eval.dbrain_image_rows import validate_image_inventory
from utils.experiment_runtime import apply_overrides
from utils.utils import load_config

INVENTORY = Path("experiments/dbrain_dti_rows.yaml")
IMAGE_INVENTORY = Path("experiments/dbrain_image_rows.yaml")
MANIFEST = Path("experiments/paper_manifest_final.yaml")
HYBRID_MODULES = frozenset(
    {
        "drcnet_hybrid_rgs.run",
        "restormer_hybrid_rgs.run",
        "drcnet_hybrid_rgs.run2d_hybrid",
        "restormer_hybrid_rgs.run2d_hybrid",
    }
)
EXPECTED_PASSES = 192
BEST = "best_loss_checkpoint.pth"
FORBIDDEN = (
    "--skip-train",
    "--checkpoint",
    "--output-root",
    "--resume",
    "--registry-path",
    "--exp-id",
    "--job-id",
)
SMOKE_ROWS = ("drcnet_rgs_k16_s010", "restormer_rgs_k16_s010", "plain_cnn_2d_k16")
SMOKE_SETS = ("dbrain.reconstruct.n_preds=1", "dbrain.reconstruct.n_context_samples=1")
NOISE_SEED = 91021
REPLICATE_SEEDS = (91031, 91041)
SEED_SETS = (  # only the training seed moves
    "dbrain.train.seed={seed}",
    f"dbrain.data.noise_seed={NOISE_SEED}",
    f"dbrain.reconstruct.seed={NOISE_SEED}",
)
SEED_ROWS = (
    "drcnet_seq_k16",
    "drcnet_rgs_k16_s010",
    "restormer_seq_k16",
    "restormer_rgs_k16_s010",
)
MDS2S_SIGMAS = (0.05, 0.1, 0.15, 0.2)
MDS2S_TRAIN_JOB = {
    0.05: "mds2s_dbrain_sigma_050_final",
    0.1: "mds2s_dbrain_sigma_100_final",
    0.15: "mds2s_dbrain_sigma_150_final",
    0.2: "mds2s_dbrain_sigma_200_final",
}
# TODO: tech debt — sigma 0.15/0.20 checkpoint location on Lightning is unverified; preflight lists them with find.
MDS2S_CKPT_ROOTS = (
    "tmp/paper_final_k16_out/mds2s/checkpoints/dbrain",
    "src/mds2s/checkpoints/dbrain",
)


def load_manifest_jobs(path: Path) -> Dict[str, dict]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    jobs = loaded["jobs"] if isinstance(loaded, dict) else loaded
    return {job["id"]: job for job in jobs}


def module_of(cmd: Sequence[str]) -> str:
    cmd = [str(token) for token in cmd]
    return cmd[cmd.index("-m") + 1]


def set_items(cmd: Sequence[str]) -> List[str]:
    cmd = [str(token) for token in cmd]
    return [cmd[index + 1] for index, token in enumerate(cmd) if token == "--set"]


def dataset_of(cmd: Sequence[str]) -> str:
    """Dataset the runner will load. Runners default to dbrain when --dataset is absent."""
    cmd = [str(token) for token in cmd]
    return cmd[cmd.index("--dataset") + 1] if "--dataset" in cmd else "dbrain"


def effective_settings(cmd: Sequence[str], src_root: Path):
    """Config the runner will see: package config.yaml plus every --set, in order."""
    package = module_of(cmd).split(".", maxsplit=1)[0]
    cfg = load_config(str(src_root / package / "config.yaml"))
    apply_overrides(cfg, set_items(cmd))
    return cfg[dataset_of(cmd)]


def passes_per_volume(settings) -> int:
    rc = settings.reconstruct
    n_ctx, n_preds = int(rc["n_context_samples"]), int(rc["n_preds"])
    mode = str(settings.data.shell_sampling_mode)
    objective = str(getattr(settings.train, "objective_mode", "hybrid")).lower()
    if mode == "sequential" or objective == "spatial":
        return n_preds
    if objective == "angular":
        return n_ctx
    return n_ctx * n_preds


def _inside(data_root: Path, path: Path) -> Path:
    data_root, path = data_root.resolve(), path.resolve()
    if data_root not in path.parents:
        raise ValueError(f"batch_path_outside_data_root {path} data_root={data_root}")
    return path


def _training_command(job: dict) -> List[str]:
    cmd = [str(token) for token in job["command"]]
    found = [flag for flag in FORBIDDEN if flag in cmd]
    if found:
        raise ValueError(f"batch_job_not_a_training_command {job['id']}: {found}")
    return cmd


def _driver_job(job_id: str, recipe: str, cmd: List[str], data_root: Path) -> dict:
    return {
        "id": job_id,
        "recipe": recipe,
        "cwd": str(data_root.resolve() / "src"),
        "append_registry_flags": False,
        "command": cmd,
    }


def _hybrid_tail(job_id: str, recipe: str, out_root: Path, exp_id: str) -> List[str]:
    return [
        "--no-images",
        "--registry-path",
        str(out_root / "registry.jsonl"),
        "--exp-id",
        exp_id,
        "--job-id",
        job_id,
        "--recipe",
        recipe,
        "--set",
        "dbrain.reconstruct.save_denoised_npy=true",
        "--set",
        f"dbrain.reconstruct.denoised_out_dir={out_root / 'arrays'}",
    ]


def _runnable(row: dict, status: str) -> None:
    if row["status"] != status or row.get("blocked_by"):
        raise ValueError(
            f"batch_row_not_runnable {row['id']} status={row['status']} "
            f"blocked_by={row.get('blocked_by')}"
        )


def build_infer_job(
    row, job, *, data_root, out_root, exp_id, extra_sets=(), suffix=""
) -> dict:
    _runnable(row, "pending_lightning")
    cmd = _training_command(job)
    if module_of(cmd) not in HYBRID_MODULES:
        raise ValueError(f"batch_row_not_hybrid {row['id']} module={module_of(cmd)}")
    job_id, recipe = row["id"] + suffix, str(job.get("recipe", job["id"]))
    cmd += [
        "--skip-train",
        "--checkpoint",
        str(data_root.resolve() / row["checkpoint"] / BEST),
        "--output-root",
        str(out_root / "rows" / job_id),
    ]
    cmd += _hybrid_tail(job_id, recipe, out_root, exp_id)
    for item in extra_sets:
        cmd += ["--set", item]
    return _driver_job(job_id, recipe, cmd, data_root)


def sampling_gain_repeats(gains_by_backbone):
    """Rule fixed before the runs: positive in every seed of every backbone."""
    if any(len(gains) != 3 for gains in gains_by_backbone.values()):
        raise ValueError("replicates_need_three_seeds")
    return all(gain > 0 for gains in gains_by_backbone.values() for gain in gains)


def build_seed_job(row, job, *, seed, data_root, out_root, exp_id) -> dict:
    cmd = _training_command(job)
    job_id = f"{row['id']}_seed{seed}"
    cmd += ["--output-root", str(out_root / "retrain_root")]
    cmd += _hybrid_tail(job_id, str(job.get("recipe", job["id"])), out_root, exp_id)
    for item in SEED_SETS:
        cmd += ["--set", item.format(seed=seed)]
    return _driver_job(job_id, "seed_replicate", cmd, data_root)


def build_retrain_job(row, job, *, data_root, out_root, retrain_root, exp_id) -> dict:
    _runnable(row, "pending_retrain")
    if row.get("output_root") != "new":
        raise ValueError(
            f"retrain_row_has_weights {row['id']} output_root={row.get('output_root')}"
        )
    cmd = _training_command(job)
    recipe = str(job.get("recipe", job["id"]))
    cmd += ["--output-root", str(retrain_root)]
    cmd += _hybrid_tail(row["id"], recipe, out_root, exp_id)
    return _driver_job(row["id"], recipe, cmd, data_root)


def mds2s_id(sigma: float) -> str:
    return f"mds2s_s{int(round(float(sigma) * 100)):03d}"


def mds2s_checkpoint(data_root: Path, sigma: float) -> Optional[Path]:
    leaf = Path(
        "bvalue_2500",
        "num_volumes_60",
        f"noise_sigma_{float(sigma)}",
        "learning_rate_0.0001",
        BEST,
    )
    for base in MDS2S_CKPT_ROOTS:
        path = data_root.resolve() / base / leaf
        if path.is_file():
            return path
    return None


def build_mds2s_job(
    sigma, *, data_root, out_root, ckpt=None, train_job=None, mc_dropout=False
) -> dict:
    job_id = mds2s_id(sigma) + ("_mcdropout" if mc_dropout else "")
    head = ["env", f"MDS2S_SAVE_VOLUME_DIR={out_root / 'arrays' / job_id}"]
    if ckpt is not None:
        cmd = head + [
            "python",
            "-m",
            "mds2s.run",
            "--dataset",
            "dbrain",
            "--skip-train",
            "--checkpoint",
            str(ckpt),
            "--seed",
            str(NOISE_SEED),
            "--reproducible",
            "true",
            "--no-wandb",
            "--no-images",
            "--noise-sigma",
            str(float(sigma)),
        ]
    elif train_job is not None:
        cmd = head + _training_command(train_job) + ["--no-images"]
        given = float(cmd[cmd.index("--noise-sigma") + 1])
        if not math.isclose(given, float(sigma)):
            raise ValueError(
                f"mds2s_train_job_sigma_mismatch {train_job['id']} {given} != {sigma}"
            )
    else:
        raise ValueError(f"mds2s_job_needs_checkpoint_or_train_job sigma={sigma}")
    if mc_dropout:
        cmd.append("--mc-dropout")
    return _driver_job(job_id, "mds2s_tier0b", cmd, data_root)


def build_wave(
    wave,
    inv,
    jobs,
    *,
    data_root: Path,
    out_root: Path,
    exp_id: str,
    src_root: Optional[Path] = None,
    rows: Optional[Sequence[str]] = None,
    require_checkpoints: bool = True,
    retrain_root: Optional[Path] = None,
) -> List[dict]:
    data_root = data_root.resolve()
    out_root = _inside(data_root, out_root)
    src_root = (src_root or data_root / "src").resolve()
    by_id = {row["id"]: row for row in inv["rows"]}

    def hybrid(row) -> bool:
        job = jobs.get(row["job"])
        return job is not None and module_of(job["command"]) in HYBRID_MODULES

    kw = dict(data_root=data_root, out_root=out_root, exp_id=exp_id)
    emitted: List[dict] = []
    if wave == "smoke":
        for row_id in SMOKE_ROWS:
            row = by_id[row_id]
            emitted.append(
                build_infer_job(
                    row,
                    jobs[row["job"]],
                    extra_sets=SMOKE_SETS,
                    suffix="__smoke",
                    **kw,
                )
            )
    elif wave == "infer":
        for row in inv["rows"]:
            if row["status"] == "pending_lightning" and hybrid(row):
                emitted.append(build_infer_job(row, jobs[row["job"]], **kw))
        for sigma in MDS2S_SIGMAS:
            ckpt = mds2s_checkpoint(data_root, sigma)
            if ckpt is None:
                logging.warning(
                    "%s has no checkpoint; it goes to the retrain wave", mds2s_id(sigma)
                )
                continue
            emitted.append(
                build_mds2s_job(
                    sigma, data_root=data_root, out_root=out_root, ckpt=ckpt
                )
            )
            if math.isclose(sigma, 0.1):
                emitted.append(
                    build_mds2s_job(
                        sigma,
                        data_root=data_root,
                        out_root=out_root,
                        ckpt=ckpt,
                        mc_dropout=True,
                    )
                )
    elif wave == "seeds":
        for row_id in SEED_ROWS:
            row = by_id[row_id]
            for seed in REPLICATE_SEEDS:
                emitted.append(build_seed_job(row, jobs[row["job"]], seed=seed, **kw))
    elif wave == "retrain":
        root = _inside(data_root, retrain_root or out_root / "retrain_root")
        for row in inv["rows"]:
            if row["status"] == "pending_retrain":
                emitted.append(
                    build_retrain_job(row, jobs[row["job"]], retrain_root=root, **kw)
                )
        for sigma in MDS2S_SIGMAS:
            if mds2s_checkpoint(data_root, sigma) is None:
                emitted.append(
                    build_mds2s_job(
                        sigma,
                        data_root=data_root,
                        out_root=out_root,
                        train_job=jobs[MDS2S_TRAIN_JOB[sigma]],
                    )
                )
    else:
        raise ValueError(f"unknown_wave {wave!r}")

    if rows is not None:
        wanted = set(rows)
        base = {job["id"].removesuffix("__smoke") for job in emitted}
        unknown = wanted - base
        if unknown:
            raise ValueError(f"batch_unknown_rows {sorted(unknown)}")
        emitted = [
            job for job in emitted if job["id"].removesuffix("__smoke") in wanted
        ]

    missing = []
    for job in emitted:
        cmd = job["command"]
        if (
            "--checkpoint" in cmd
            and not Path(cmd[cmd.index("--checkpoint") + 1]).is_file()
        ):
            missing.append(job["id"])
        if wave != "smoke" and module_of(cmd) in HYBRID_MODULES:
            passes = passes_per_volume(effective_settings(cmd, src_root))
            if passes != EXPECTED_PASSES:
                raise ValueError(f"batch_passes_mismatch {job['id']} passes={passes}")
    if missing and require_checkpoints:
        raise FileNotFoundError(f"batch_missing_checkpoints {sorted(missing)}")
    return emitted


def array_path(out_root: Path, row_id: str) -> Path:
    name = (
        "denoised_mds2s.npy"
        if row_id.startswith("mds2s_")
        else f"denoised_{row_id}.npy"
    )
    return out_root / "arrays" / row_id / name


def promote(inv, image_inv, sources: Sequence[Path], data_root: Path):
    """Inventory copies with every pending row whose array exists marked ready."""
    data_root = data_root.resolve()
    dti, image = copy.deepcopy(inv), copy.deepcopy(image_inv)
    dti_ids, image_ids = [], []
    for row in dti["rows"]:
        if row["status"] not in {"pending_lightning", "pending_retrain"}:
            continue
        for src in sources:
            arr = array_path(src.resolve(), row["id"])
            if arr.is_file():
                row["status"] = "ready"
                row.pop("blocked_by", None)
                row["source"] = {
                    "kind": "array",
                    "path": str(arr.relative_to(data_root)),
                }
                dti_ids.append(row["id"])
                break
    have = {row["id"] for row in image["rows"]}
    for sigma in MDS2S_SIGMAS:
        row_id = mds2s_id(sigma)
        for src in sources:
            native = src.resolve() / "arrays" / row_id / NATIVE_NPY
            if native.is_file() and row_id not in have:
                image["rows"].append(
                    {
                        "id": row_id,
                        "label": f"MD-S2S sigma={float(sigma):.2f}",
                        "sigma": float(sigma),
                        "source": {
                            "kind": "dwi01_npy",
                            "path": str(native.relative_to(data_root)),
                        },
                    }
                )
                image_ids.append(row_id)
                break
    validate_image_inventory(image)
    return dti, image, dti_ids, image_ids


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--wave",
        choices=("smoke", "infer", "retrain", "promote", "seeds"),
        required=True,
    )
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--rows", default=None, help="Comma-separated job ids subset.")
    parser.add_argument("--retrain-root", type=Path, default=None)
    parser.add_argument("--promote-from", type=Path, action="append", default=[])
    parser.add_argument(
        "--require-checkpoints", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    out_root = _inside(data_root, args.out_root)
    inv = load_inventory(data_root / INVENTORY)

    if args.wave == "promote":
        image_inv = yaml.safe_load(
            (data_root / IMAGE_INVENTORY).read_text(encoding="utf-8")
        )
        dti, image, dti_ids, image_ids = promote(
            inv, image_inv, args.promote_from or [out_root], data_root
        )
        out_root.mkdir(parents=True, exist_ok=True)
        dti_path = out_root / "dbrain_dti_rows.batch.yaml"
        dti_path.write_text(yaml.safe_dump(dti, sort_keys=False), encoding="utf-8")
        load_inventory(dti_path)
        (out_root / "dbrain_image_rows.batch.yaml").write_text(
            yaml.safe_dump(image, sort_keys=False), encoding="utf-8"
        )
        (out_root / "promoted_rows.txt").write_text(",".join(dti_ids), encoding="utf-8")
        (out_root / "promoted_image_rows.txt").write_text(
            ",".join(image_ids), encoding="utf-8"
        )
        print(json.dumps({"dti_rows": dti_ids, "image_rows": image_ids}, indent=2))
        return

    jobs = load_manifest_jobs(data_root / MANIFEST)
    rows = [item.strip() for item in args.rows.split(",")] if args.rows else None
    emitted = build_wave(
        args.wave,
        inv,
        jobs,
        data_root=data_root,
        out_root=out_root,
        exp_id=args.exp_id or f"tier0b_{args.wave}",
        rows=rows,
        require_checkpoints=args.require_checkpoints,
        retrain_root=args.retrain_root,
    )
    text = yaml.safe_dump({"jobs": emitted}, sort_keys=False)
    if args.dry_run:
        print(text)
        print(json.dumps({"wave": args.wave, "jobs": [job["id"] for job in emitted]}))
        return
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "driver_manifest.yaml").write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "wave": args.wave,
                "jobs": len(emitted),
                "manifest": str(out_root / "driver_manifest.yaml"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
