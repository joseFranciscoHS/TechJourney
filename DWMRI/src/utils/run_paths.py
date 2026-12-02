"""Checkpoint directories that do not silently share weights across runs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from utils.experiment_runtime import losses_dir_from_train_checkpoint_dir
from utils.repro_seed import resolve_noise_seed
from utils.training_patch_subset import training_subset_checkpoint_segment
from utils.utils import noise_path_segment

CANONICAL_MASK_P = 0.3
# TODO: tech debt — paper canonical seeds per dataset; move to config when multi-subject (Tier 2) lands
CANONICAL_SEED = {"dbrain": 91021, "stanford": 91022}
FINGERPRINT_FILE = "train_fingerprint.json"

# TODO: tech debt — fingerprint keys are an allowlist; add new training knobs here
_KEYS = {
    "data": (
        "shell_sampling_mode",
        "shell_gradient_volumes",
        "num_volumes",
        "num_input_volumes",
        "target_channel",
        "noise_type",
        "noise_sigma",
        "noise_n_coils",
        "bvalue",
        "num_b0s",
        "take_x",
        "take_y",
        "take_z",
        "patch_size",
        "step",
        "patch_filter_method",
    ),
    "train": (
        "seed",
        "mask_p",
        "learning_rate",
        "batch_size",
        "num_epochs",
        "subset_fraction",
        "subset_max_patches",
        "supervised",
        "objective_mode",
        "progressive",
    ),
}


class CheckpointCollisionError(RuntimeError):
    """A training directory already holds weights from a different configuration."""


def train_variant_segment(settings, dataset, *, progressive_applies) -> str:
    """Empty for paper settings so existing checkpoints keep resolving for --skip-train."""
    if dataset not in CANONICAL_SEED:
        raise ValueError(f"train_variant_unknown_dataset {dataset!r}")
    mask_p = float(settings.train.mask_p)
    if not 0.0 <= mask_p < 1.0:
        raise ValueError(f"train_variant_bad_mask_p {mask_p}")
    parts = []
    if abs(mask_p - CANONICAL_MASK_P) > 1e-9:
        parts.append("maskp" + f"{mask_p:g}".replace(".", "p"))
    seed = int(getattr(settings.train, "seed", 42))
    if seed != CANONICAL_SEED[dataset]:
        parts.append(f"seed{seed}")
    if dataset == "dbrain" and resolve_noise_seed(settings) != CANONICAL_SEED["dbrain"]:
        parts.append(f"noise{resolve_noise_seed(settings)}")
    progressive = getattr(settings.train, "progressive", None)
    if progressive_applies and not bool(getattr(progressive, "enabled", False)):
        parts.append("progoff")
    return "_var_" + "_".join(parts) if parts else ""


def _plain(value):
    """JSON-stable value. Munch and tuples become plain dicts and lists."""
    if hasattr(value, "toDict"):
        value = value.toDict()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def training_fingerprint(settings, *, runner, dataset) -> dict:
    fingerprint = {
        "runner": runner,
        "dataset": dataset,
        "noise_seed": resolve_noise_seed(settings) if dataset == "dbrain" else None,
        "model": settings.model,
    }
    for block, keys in _KEYS.items():
        source = getattr(settings, block)
        fingerprint[block] = {key: getattr(source, key, None) for key in keys}
    return _plain(fingerprint)


def _diff(stored, current) -> str:
    keys = sorted(set(stored) | set(current))
    changes = []
    for key in keys:
        old = stored.get(key)
        new = current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changes.extend(
                f"{key}.{sub}: {old.get(sub)!r} -> {new.get(sub)!r}"
                for sub in sorted(set(old) | set(new))
                if old.get(sub) != new.get(sub)
            )
        elif old != new:
            changes.append(f"{key}: {old!r} -> {new!r}")
    return "; ".join(changes)


def ensure_training_dir(checkpoint_dir, fingerprint, *, resume) -> str:
    """Refuse to train into a directory whose weights belong to another config.

    Returns ``fresh``, ``resume``, or ``adopted_legacy``.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    fp_path = os.path.join(checkpoint_dir, FINGERPRINT_FILE)
    has_ckpt = any(Path(checkpoint_dir).rglob("*.pth"))
    if os.path.isfile(fp_path):
        stored = json.loads(Path(fp_path).read_text())
        if stored != fingerprint and has_ckpt:
            raise CheckpointCollisionError(
                f"checkpoint_dir_fingerprint_mismatch {checkpoint_dir}: "
                f"{_diff(stored, fingerprint)}; use a new --output-root"
            )
        if stored == fingerprint:
            return "resume" if has_ckpt else "fresh"
    elif has_ckpt and not resume:
        raise CheckpointCollisionError(
            f"checkpoint_dir_legacy {checkpoint_dir}: checkpoints without "
            f"{FINGERPRINT_FILE}; pass --resume to adopt it or use a new --output-root"
        )
    Path(fp_path).write_text(json.dumps(fingerprint, indent=2, sort_keys=True))
    return "adopted_legacy" if has_ckpt else "fresh"


@dataclass(frozen=True)
class RunDirs:
    checkpoint: str
    loss: str
    metrics: str
    images: str


def run_dirs(
    settings, *, dataset, vol_seg, extra_segments=(), progressive_applies
) -> RunDirs:
    """Single path builder.

    Mid is ``[b<bvalue>, vol_seg, subset?, *extra, variant?]`` then noise and learning
    rate. ``vol_seg`` already carries the runner prefix (``2d_`` for 2D);
    ``extra_segments`` holds ``_bb_<tag>``. Order matches the checkpoints on Lightning.
    """
    subset = training_subset_checkpoint_segment(settings.train)
    variant = train_variant_segment(
        settings, dataset, progressive_applies=progressive_applies
    )
    mid = [f"b{getattr(settings.data, 'bvalue', 2500)}", vol_seg]
    mid += (
        ([subset] if subset else [])
        + [segment for segment in extra_segments if segment]
        + ([variant] if variant else [])
    )
    tail = [
        noise_path_segment(
            getattr(settings.data, "noise_type", "rician"),
            getattr(settings.data, "noise_sigma", 0.1),
        ),
        f"learning_rate_{settings.train.learning_rate}",
    ]
    return RunDirs(
        checkpoint=os.path.join(settings.train.checkpoint_dir, *mid, *tail),
        loss=os.path.join(
            losses_dir_from_train_checkpoint_dir(settings.train.checkpoint_dir),
            *mid,
            *tail,
        ),
        metrics=os.path.join(settings.reconstruct.metrics_dir, *mid, *tail),
        images=os.path.join(settings.reconstruct.images_dir, *mid, *tail),
    )
