from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

np.random.seed(91021)


def compute_valid_patch_coords(
    image,
    patch_size,
    step,
    clean_data=None,
    mask=None,
    patch_filter_method="none",
    min_signal_threshold=0.0,
):
    """
    First pass only: compute valid (x, y, z) coordinates for sliding windows
    with optional patch filtering. Does not allocate the full patch array.

    Args:
        image: 4D array (volumes, X, Y, Z)
        patch_size: tuple (volumes, patch_x, patch_y, patch_z)
        step: step size for sliding window
        clean_data: optional 4D array (volumes, X, Y, Z) for threshold filtering
        mask: optional 3D boolean array (X, Y, Z) for otsu filtering
        patch_filter_method: "none", "threshold", or "otsu"
        min_signal_threshold: threshold for "threshold" method

    Returns:
        valid_coords: list of (x, y, z)
        patch_size: same tuple as input (for convenience)
    """
    logging.info(
        f"Creating sliding windows: patch_size={patch_size}, step={step}, "
        f"filter_method={patch_filter_method}, threshold={min_signal_threshold}"
    )

    spatial_patches_per_dim = []
    for i in range(1, len(patch_size)):
        patches = (image.shape[i] - patch_size[i]) // step + 1
        spatial_patches_per_dim.append(patches)

    total_spatial_patches = np.prod(spatial_patches_per_dim)

    logging.info(
        f"Potential patches: {total_spatial_patches:,} with dimensions {spatial_patches_per_dim}"
    )
    logging.info(
        f"Patch channel dim={patch_size[0]} (stack size K for RGS or full V for sequential)"
    )

    valid_coords = []
    skipped_count = 0

    for x in range(0, image.shape[1] - patch_size[1] + 1, step):
        for y in range(0, image.shape[2] - patch_size[2] + 1, step):
            for z in range(0, image.shape[3] - patch_size[3] + 1, step):
                include_patch = True

                if patch_filter_method == "threshold" and clean_data is not None:
                    clean_patch = clean_data[
                        :,
                        x : x + patch_size[1],
                        y : y + patch_size[2],
                        z : z + patch_size[3],
                    ]
                    if clean_patch.max() <= min_signal_threshold:
                        include_patch = False

                elif patch_filter_method == "otsu" and mask is not None:
                    mask_patch = mask[
                        x : x + patch_size[1],
                        y : y + patch_size[2],
                        z : z + patch_size[3],
                    ]
                    if mask_patch.sum() == 0:
                        include_patch = False

                if include_patch:
                    valid_coords.append((x, y, z))
                else:
                    skipped_count += 1

    num_valid_patches = len(valid_coords)

    if patch_filter_method != "none":
        logging.info(
            f"Patch filtering: kept {num_valid_patches:,} patches, "
            f"skipped {skipped_count:,} ({100 * skipped_count / total_spatial_patches:.1f}%)"
        )

    return valid_coords, patch_size


class TrainingDataSet(torch.utils.data.Dataset):
    """
    Lazy training dataset: stores only valid patch coordinates and slices
    from the 4D volume in __getitem__, so the full patch array is never
    materialized in RAM.

    **sequential**: full shell G is loaded and K-sized sequential sliding windows
    are formed over gradient indices. For each spatial patch sample, one window
    start is drawn at random. The supervised/masked target is always
    ``target_channel`` (typically K-1, i.e. the last slot in each window).

    **rgs** (RGS–Hybrid): Full shell has G gradient volumes. Each sample draws K
    distinct indices without replacement (order = draw order), stacks K patches,
    applies Bernoulli mask only on ``target_channel`` (default K-1).
    """

    def __init__(
        self,
        data: np.ndarray,
        patch_size=32,
        step=16,
        mask_p=0.3,
        clean_data: np.ndarray = None,
        brain_mask: np.ndarray = None,
        patch_filter_method: str = "none",
        min_signal_threshold: float = 0.0,
        shell_sampling_mode: str = "sequential",
        num_input_volumes: Optional[int] = None,
        target_channel: int = 9,
        objective_mode: str = "hybrid",
        sample_rng_seed: Optional[int] = None,
        bvecs: Optional[np.ndarray] = None,
        bvals: Optional[np.ndarray] = None,
        supervised: bool = False,
    ):
        """
        Args:
            data: noisy 4D array (X, Y, Z, volumes)
            shell_sampling_mode: "sequential" or "rgs"
            num_input_volumes: K stacked channels (required for rgs and sequential)
                must be <= G.
            target_channel: 0-based channel index for mask + loss (typically K-1)
            objective_mode: "hybrid", "angular", or "spatial". Non-hybrid modes
                are supported for RGS only and change how the target volume is used.
            sample_rng_seed: Seed for per-sample RGS/sequential draws and Bernoulli spatial masks.
                If None, uses an unseeded Generator (legacy behavior).
        """
        self.shell_sampling_mode = shell_sampling_mode
        self.objective_mode = str(objective_mode).lower()
        if self.objective_mode not in {"hybrid", "angular", "spatial"}:
            raise ValueError(
                f"objective_mode must be one of hybrid/angular/spatial, got {objective_mode!r}"
            )
        if self.objective_mode != "hybrid" and shell_sampling_mode != "rgs":
            raise ValueError(
                f"objective_mode={self.objective_mode!r} is supported only with shell_sampling_mode='rgs'"
            )
        self.target_channel = int(target_channel)
        if (bvecs is None) != (bvals is None):
            raise ValueError("bvecs and bvals must be provided together")
        self.bvecs = bvecs
        self.bvals = bvals
        self.bvals_max = float(np.max(bvals)) if bvals is not None else 1.0
        if self.bvals_max <= 0:
            self.bvals_max = 1.0
        self._rng = (
            np.random.default_rng(sample_rng_seed)
            if sample_rng_seed is not None
            else np.random.default_rng()
        )

        logging.info(
            f"Initializing DataSet: data.shape={data.shape}, patch_size={patch_size}, "
            f"step={step}, mask_p={mask_p}, filter_method={patch_filter_method}, "
            f"shell_sampling_mode={shell_sampling_mode}, objective_mode={self.objective_mode}"
        )

        self.n_vols = data.shape[-1]
        self.data_transposed = np.transpose(data, (3, 0, 1, 2))
        logging.info(f"Noisy data transposed to: {self.data_transposed.shape}")

        clean_data_transposed = None
        if clean_data is not None:
            clean_data_transposed = np.transpose(clean_data, (3, 0, 1, 2))
            logging.info(f"Clean data transposed to: {clean_data_transposed.shape}")

        self.supervised = bool(supervised)
        self.clean_transposed = None
        if self.supervised:
            if clean_data is None or clean_data.shape != data.shape:
                clean_shape = None if clean_data is None else clean_data.shape
                raise ValueError(
                    "supervised_requires_clean_data "
                    f"noisy={data.shape} clean={clean_shape}"
                )
            if (
                shell_sampling_mode not in {"rgs", "sequential"}
                or self.objective_mode != "hybrid"
            ):
                raise ValueError(
                    "supervised_requires_hybrid "
                    f"mode={shell_sampling_mode} objective={self.objective_mode}"
                )
            # (V, X, Y, Z), same order as data_transposed.
            self.clean_transposed = clean_data_transposed

        if isinstance(patch_size, int):
            if shell_sampling_mode in {"rgs", "sequential"}:
                k = num_input_volumes if num_input_volumes is not None else 10
                patch_size_tuple = (k, patch_size, patch_size, patch_size)
            else:
                patch_size_tuple = (self.n_vols, patch_size, patch_size, patch_size)
        else:
            patch_size_tuple = patch_size

        if shell_sampling_mode in {"rgs", "sequential"}:
            self.num_input_volumes = int(
                num_input_volumes
                if num_input_volumes is not None
                else patch_size_tuple[0]
            )
            if self.num_input_volumes > self.n_vols:
                raise ValueError(
                    f"num_input_volumes={self.num_input_volumes} exceeds shell size G={self.n_vols}"
                )
            if (
                self.objective_mode == "angular"
                and self.num_input_volumes >= self.n_vols
            ):
                raise ValueError(
                    "angular objective requires num_input_volumes < shell size G so the target volume can be excluded"
                )
            if self.objective_mode == "spatial" and self.num_input_volumes != 1:
                raise ValueError(
                    f"spatial objective requires num_input_volumes=1, got {self.num_input_volumes}"
                )
            if self.objective_mode == "hybrid" and not (
                0 <= self.target_channel < self.num_input_volumes
            ):
                raise ValueError(
                    f"target_channel={self.target_channel} must be in [0, {self.num_input_volumes - 1}]"
                )
        else:
            self.num_input_volumes = self.n_vols

        self.valid_coords, self.patch_size_tuple = compute_valid_patch_coords(
            self.data_transposed,
            patch_size_tuple,
            step,
            clean_data=clean_data_transposed,
            mask=brain_mask,
            patch_filter_method=patch_filter_method,
            min_signal_threshold=min_signal_threshold,
        )

        if len(self.valid_coords) == 0:
            raise ValueError(
                "No valid patches found after filtering. Cannot create empty dataset."
            )

        self.n_volumes = self.n_vols
        self.n_windows = max(0, self.n_vols - self.num_input_volumes + 1)
        if shell_sampling_mode == "rgs":
            self.total_samples = len(self.valid_coords)
        elif shell_sampling_mode == "sequential":
            if self.n_windows <= 0:
                raise ValueError(
                    f"sequential mode requires K<=G, got K={self.num_input_volumes}, G={self.n_vols}"
                )
            self.total_samples = len(self.valid_coords)
        else:
            self.total_samples = len(self.valid_coords) * self.n_volumes

        self.mask_p = mask_p
        logging.info(
            f"Lazy dataset: {len(self.valid_coords):,} valid patches, "
            f"total_samples={self.total_samples:,} (mode={shell_sampling_mode})"
        )

    def __getitem__(self, index: int):
        target_volume_idx = 0
        px, py, pz = (
            self.patch_size_tuple[1],
            self.patch_size_tuple[2],
            self.patch_size_tuple[3],
        )

        if self.shell_sampling_mode == "rgs" and self.objective_mode == "angular":
            window_idx = index
            x, y, z = self.valid_coords[window_idx]
            target_volume_idx = int(self._rng.integers(0, self.n_vols))
            others = np.array(
                [i for i in range(self.n_vols) if i != target_volume_idx],
                dtype=np.int64,
            )
            indices = self._rng.choice(
                others, size=self.num_input_volumes, replace=False
            )
            window = self.data_transposed[
                indices, x : x + px, y : y + py, z : z + pz
            ].copy()
            window = torch.from_numpy(window).float()
        elif self.shell_sampling_mode == "rgs" and self.objective_mode == "spatial":
            window_idx = index
            x, y, z = self.valid_coords[window_idx]
            target_volume_idx = int(self._rng.integers(0, self.n_vols))
            indices = np.array([target_volume_idx], dtype=np.int64)
            window = self.data_transposed[
                indices, x : x + px, y : y + py, z : z + pz
            ].copy()
            window = torch.from_numpy(window).float()
        elif self.shell_sampling_mode == "rgs":
            window_idx = index
            x, y, z = self.valid_coords[window_idx]
            k = self.num_input_volumes
            indices = self._rng.choice(self.n_vols, size=k, replace=False)
            window = self.data_transposed[
                indices, x : x + px, y : y + py, z : z + pz
            ].copy()
            window = torch.from_numpy(window).float()
        elif self.shell_sampling_mode == "sequential":
            window_idx = index
            # TODO: tech debt — evaluate whether random per-sample window starts need stratified coverage across epochs.
            grad_window_start = int(self._rng.integers(0, self.n_windows))
            x, y, z = self.valid_coords[window_idx]
            grad_idx = slice(
                grad_window_start, grad_window_start + self.num_input_volumes
            )
            indices = np.arange(
                grad_window_start,
                grad_window_start + self.num_input_volumes,
                dtype=np.int64,
            )
            window = self.data_transposed[
                grad_idx, x : x + px, y : y + py, z : z + pz
            ].copy()
            window = torch.from_numpy(window).float()
        else:
            window_idx = index // self.n_volumes
            target_volume_idx = index % self.n_volumes
            x, y, z = self.valid_coords[window_idx]
            indices = np.arange(self.n_volumes, dtype=np.int64)
            window = self.data_transposed[:, x : x + px, y : y + py, z : z + pz].copy()
            window = torch.from_numpy(window).float()

        window_shape = list(window.shape[1:])
        p_mtx = self._rng.random(size=window_shape)
        mask = (p_mtx > self.mask_p).astype(np.double)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        x_masked = window.clone()
        if self.objective_mode == "angular":
            noisy_target_np = self.data_transposed[
                target_volume_idx : target_volume_idx + 1,
                x : x + px,
                y : y + py,
                z : z + pz,
            ].copy()
            noisy_target_volume = torch.from_numpy(noisy_target_np).float()
            mask = torch.ones_like(noisy_target_volume)
        elif self.objective_mode == "spatial":
            x_masked[0] = x_masked[0] * mask.squeeze(0)
            noisy_target_volume = window[0:1]
        elif self.shell_sampling_mode in {"rgs", "sequential"}:
            tc = self.target_channel
            if self.supervised:
                g = int(indices[tc])
                mask = torch.ones_like(mask)
                noisy_target_volume = torch.from_numpy(
                    self.clean_transposed[
                        g : g + 1, x : x + px, y : y + py, z : z + pz
                    ].copy()
                ).float()
            else:
                volume_masked = x_masked[tc] * mask.squeeze(0)
                x_masked[tc] = volume_masked
                noisy_target_volume = window[tc : tc + 1]
        else:
            volume_masked = x_masked[target_volume_idx] * mask.squeeze(0)
            x_masked[target_volume_idx] = volume_masked
            noisy_target_volume = window[target_volume_idx : target_volume_idx + 1]

        logging.debug(
            f"__getitem__ index={index}, window_idx={window_idx}, "
            f"x_masked.shape={x_masked.shape}, noisy_target_volume.shape={noisy_target_volume.shape}"
        )
        orientation_info = torch.empty(0)
        if self.bvecs is not None:
            bvecs_k = self.bvecs[indices]
            bvals_k = self.bvals[indices] / self.bvals_max
            orientation_info = torch.tensor(
                np.column_stack([bvecs_k, bvals_k]), dtype=torch.float32
            )

        return x_masked, mask, noisy_target_volume, orientation_info

    def __len__(self):
        return self.total_samples
