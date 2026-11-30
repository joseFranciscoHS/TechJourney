import argparse
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mds2s.evaluation import (
    MC_DROPOUT_SUBDIR,
    eval_crop,
    export_mds2s_arm,
    resolve_reconstruct_checkpoint,
    xyzv_to_zvxy,
    zvxy_to_xyzv,
)
from mds2s.fit import fit_model
from mds2s.model import Self2self
from mds2s.reconstruction import reconstruct_dwis
from paper_eval.dti_metrics import evaluate_dti_canonical, save_dti_metrics
from utils import setup_logging
from utils.checkpoint import load_checkpoint
from utils.data import DBrainDataLoader, StanfordDataLoader
from utils.eval_protocol import (
    apply_primary_postprocess,
    canonical_metrics_policy,
    evaluate_image_canonical,
    legacy_rescale_flags,
    primary_metrics,
    save_image_metrics,
    save_run_manifest,
)
from utils.experiment_runtime import losses_dir_from_train_checkpoint_dir
from utils.metrics import fully_compare_volumes, visualize_single_volume
from utils.repro_seed import configure_cudnn, set_seed
from utils.utils import load_config

try:
    import wandb
except ImportError:  # pragma: no cover - optional dependency in batch/smoke runs
    wandb = None


def _resolve_device(device_value: str) -> str:
    if device_value == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    if device_value == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            logging.warning("MPS requested but unavailable; falling back to CPU.")
            return "cpu"
    return device_value


def main(
    dataset: str,
    train: bool = True,
    reconstruct: bool = True,
    generate_images: bool = True,
    use_wandb: bool = True,
    seed_override: int | None = None,
    reproducible_override: bool | None = None,
    nii_path_override: str | None = None,
    bvecs_path_override: str | None = None,
    device_override: str | None = None,
    num_epochs_override: int | None = None,
    noise_sigma_override: float | None = None,
    checkpoint_override: str | None = None,
    mc_dropout_override: bool | None = None,
):
    # Setup logging
    log_file = setup_logging(log_level=logging.INFO)
    logging.info(f"Starting training with dataset: {dataset}")

    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "config.yaml")

    logging.info(f"Loading config from: {config_path}")

    settings = load_config(config_path)
    logging.info("Configuration loaded successfully")

    if dataset == "dbrain":
        logging.info("Using DBrain dataset configuration")
        settings = settings.dbrain
        if noise_sigma_override is not None:
            settings.data.noise_sigma = float(noise_sigma_override)
        if nii_path_override is not None:
            settings.data.nii_path = nii_path_override
        if bvecs_path_override is not None:
            settings.data.bvecs_path = bvecs_path_override
        data_loader = DBrainDataLoader(
            nii_path=settings.data.nii_path,
            bvecs_path=settings.data.bvecs_path,
            bvalue=settings.data.bvalue,
            noise_sigma=settings.data.noise_sigma,
        )
        logging.info(
            f"DBrainDataLoader initialized with noise_sigma={settings.data.noise_sigma}"
        )
    elif dataset == "stanford":
        logging.info("Using Stanford dataset configuration")
        settings = settings.stanford
        if noise_sigma_override is not None:
            settings.data.noise_sigma = float(noise_sigma_override)
        data_loader = StanfordDataLoader(
            bvalue=settings.data.bvalue,
            noise_sigma=settings.data.noise_sigma,
        )
        logging.info("StanfordDataLoader initialized")
    else:
        raise ValueError(f"Invalid dataset: {dataset}")
    seed = int(
        seed_override
        if seed_override is not None
        else getattr(settings.train, "seed", 42)
    )
    reproducible = bool(
        reproducible_override
        if reproducible_override is not None
        else getattr(settings.train, "reproducible", False)
    )
    set_seed(seed)
    configure_cudnn(fast=not reproducible)
    if device_override is not None:
        resolved_device = _resolve_device(str(device_override))
        settings.train.device = resolved_device
        settings.reconstruct.device = resolved_device
    if num_epochs_override is not None:
        settings.train.num_epochs = int(num_epochs_override)
    mc_dropout = bool(
        mc_dropout_override
        if mc_dropout_override is not None
        else getattr(settings.reconstruct, "mc_dropout", False)
    )

    if wandb is None:
        use_wandb = False
    logging.info("Setting up wandb...")
    wandb_run = None
    try:
        if use_wandb:
            wandb_run = wandb.init(
                project="DWMRI-Denoising",
                config={
                    "dataset": dataset,
                    "model_name": "MDS2S",
                    **settings.toDict(),
                },
            )
        else:
            logging.info("wandb disabled (use_wandb=False).")
        logging.info("Loading data...")
        original_from_loader, noisy_data = data_loader.load_data()
        clean_reference = original_from_loader is not None
        if original_from_loader is None:
            logging.info(
                "original_data is None (Stanford loader has no separate GT); "
                "using normalized volume as reference for metrics/visuals"
            )
            original_data = noisy_data
        else:
            original_data = original_from_loader
        logging.info(f"Noisy data shape: {noisy_data.shape}")

        # Permute from (X, Y, Z, Bvalues) to (Z, Bvalues, X, Y)
        # taking Z as different data points for training
        # taking B values as channels
        # taking X and Y as spatial dimensions to predict
        logging.info(f"Transposing data with num_volumes={settings.data.num_volumes}")
        # omitting the b0s from the data
        take_volumes = settings.data.num_b0s + settings.data.num_volumes
        gt_xyzv_for_dti = (
            original_from_loader[..., :take_volumes].astype(np.float64).copy()
            if clean_reference
            else None
        )
        noisy_data = np.transpose(
            noisy_data[..., settings.data.num_b0s : take_volumes],
            (2, 3, 0, 1),
        )
        original_data = np.transpose(
            original_data[..., settings.data.num_b0s : take_volumes],
            (2, 3, 0, 1),
        )
        logging.info(f"Transposed data shape: {noisy_data.shape}")
        logging.info(
            f"Data type: {noisy_data.dtype}, Min: {noisy_data.min():.4f}, Max: {noisy_data.max():.4f}, Mean: {noisy_data.mean():.4f}"
        )

        x_train = torch.from_numpy(noisy_data).type(torch.float)
        logging.info(
            f"Converted to torch tensor: {x_train.shape}, dtype: {x_train.dtype}"
        )

        train_set = TensorDataset(x_train)
        train_loader = DataLoader(
            train_set, batch_size=settings.train.batch_size, shuffle=True
        )
        logging.info(
            f"DataLoader created with batch_size={settings.train.batch_size}, num_batches={len(train_loader)}"
        )

        logging.info("Initializing Self2self model...")
        model = Self2self(
            in_channel=settings.model.in_channel,
            out_channel=settings.model.out_channel,
            p=settings.train.dropout_p,
        )
        logging.info(
            f"Model initialized - in_channel: {settings.model.in_channel}, out_channel: {settings.model.out_channel}, dropout_p: {settings.train.dropout_p}"
        )
        logging.info(
            f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}"
        )

        logging.info("Setting up optimizer and scheduler...")
        optimizer = torch.optim.Adam(
            model.parameters(), lr=settings.train.learning_rate
        )
        logging.info(f"Optimizer: Adam(lr={settings.train.learning_rate})")

        scheduler = None
        if settings.train.use_scheduler:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=settings.train.scheduler_step_size,
                gamma=settings.train.scheduler_gamma,
            )
            logging.info(
                f"Scheduler: StepLR(step_size={settings.train.scheduler_step_size}, "
                f"gamma={settings.train.scheduler_gamma})"
            )

        logging.info(f"Training device: {settings.train.device}")
        logging.info(f"Number of epochs: {settings.train.num_epochs}")
        logging.info(f"Mask probability: {settings.train.mask_p}")
        logging.info(f"Checkpoint directory: {settings.train.checkpoint_dir}")

        # setting checkpoint dir taking into account run/model parameters
        checkpoint_dir = os.path.join(
            settings.train.checkpoint_dir,
            f"bvalue_{settings.data.bvalue}",
            f"num_volumes_{settings.data.num_volumes}",
            f"noise_sigma_{settings.data.noise_sigma}",
            f"learning_rate_{settings.train.learning_rate}",
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        # setting loss dir taking into account run/model parameters
        _loss_train_root = losses_dir_from_train_checkpoint_dir(
            settings.train.checkpoint_dir
        )
        loss_dir = os.path.join(
            _loss_train_root,
            f"bvalue_{settings.data.bvalue}",
            f"num_volumes_{settings.data.num_volumes}",
            f"noise_sigma_{settings.data.noise_sigma}",
            f"learning_rate_{settings.train.learning_rate}",
        )
        os.makedirs(loss_dir, exist_ok=True)

        # Training
        if train:
            fit_model(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_loader=train_loader,
                num_epochs=settings.train.num_epochs,
                device=settings.train.device,
                mask_p=settings.train.mask_p,
                checkpoint_dir=checkpoint_dir,
                loss_dir=loss_dir,
            )

            logging.info("Training setup completed successfully")
            logging.info(f"Training completed. Log file: {log_file}")

        if reconstruct:
            logging.info("Reconstructing DWIs...")
            checkpoint_path = resolve_reconstruct_checkpoint(
                checkpoint_dir, checkpoint_override
            )
            del model
            reconstruct_model = Self2self(
                in_channel=settings.model.in_channel,
                out_channel=settings.model.out_channel,
                p=settings.train.dropout_p,
            )
            reconstruct_model, _, _, _, _, _ = load_checkpoint(
                model=reconstruct_model,
                optimizer=optimizer,
                filename=checkpoint_path,
                device=settings.reconstruct.device,
            )
            reconstruct_loader = DataLoader(train_set, batch_size=1, shuffle=False)
            reconstructed_dwis = reconstruct_dwis(
                model=reconstruct_model,
                data_loader=reconstruct_loader,
                device=settings.reconstruct.device,
                data_shape=x_train.shape,
                mask_p=settings.reconstruct.mask_p,
                n_preds=settings.reconstruct.n_preds,
                mc_dropout=mc_dropout,
            )
            logging.info(f"Reconstructed DWIs shape: {reconstructed_dwis.shape}")
            logging.info(
                f"Reconstructed DWIs min: {reconstructed_dwis.min():.4f}, "
                f"max: {reconstructed_dwis.max():.4f}, "
                f"mean: {reconstructed_dwis.mean():.4f}"
            )
            logging.info(f"Reconstructed DWIs dtype: {reconstructed_dwis.dtype}")
            nb0 = int(settings.data.num_b0s)
            n_dwi = int(settings.data.num_volumes)
            crop = eval_crop(settings.data)
            # TODO: tech debt — MD-S2S trains and reconstructs on Z=97; eval crops to take_z after reconstruction (per-slice 2D model, so slices 0..95 are unaffected)
            recon_native_xyzv = zvxy_to_xyzv(
                reconstructed_dwis, n_volumes=n_dwi, crop=crop
            )
            ref_xyzv = zvxy_to_xyzv(original_data, n_volumes=n_dwi, crop=crop)
            noisy_xyzv = zvxy_to_xyzv(noisy_data, n_volumes=n_dwi, crop=crop)
            tx, ty, tz = crop
            gt_full01_xyzv = (
                None if gt_xyzv_for_dti is None else gt_xyzv_for_dti[:tx, :ty, :tz]
            )
            logging.info(
                "MD-S2S eval layout (X, Y, Z, V) shape=%s crop=%s",
                recon_native_xyzv.shape,
                tuple(recon_native_xyzv.shape[:3]),
            )

            run_leaf = os.path.join(
                f"bvalue_{settings.data.bvalue}",
                f"num_volumes_{n_dwi}",
                f"noise_sigma_{settings.data.noise_sigma}",
                f"learning_rate_{settings.train.learning_rate}",
            )
            metrics_dir = os.path.join(settings.reconstruct.metrics_dir, run_leaf)
            if mc_dropout:
                metrics_dir = os.path.join(metrics_dir, MC_DROPOUT_SUBDIR)
            os.makedirs(metrics_dir, exist_ok=True)

            vol_dir = os.environ.get("MDS2S_SAVE_VOLUME_DIR", "").strip()
            gtab = data_loader.load_gradient_table()
            if vol_dir and gt_full01_xyzv is not None:
                affine = getattr(data_loader, "affine_", None)
                if affine is None:
                    logging.warning(
                        "MD-S2S export: no affine available; using 1.4mm identity"
                    )
                    affine = np.eye(4, dtype=np.float64)
                    affine[0, 0] = affine[1, 1] = affine[2, 2] = 1.4
                export_mds2s_arm(
                    vol_dir,
                    recon_native_xyzv,
                    gt_full01_xyzv,
                    getattr(data_loader, "norm_params_", None),
                    gtab.bvals,
                    gtab.bvecs,
                    nb0=nb0,
                    affine=affine,
                )
            elif vol_dir:
                logging.warning(
                    "MDS2S_SAVE_VOLUME_DIR ignored: no clean GT b0s for %s",
                    dataset,
                )

            roi_threshold = getattr(settings.reconstruct, "metrics_roi_threshold", None)
            image_metrics = evaluate_image_canonical(
                recon_native_xyzv,
                ref_xyzv,
                roi_threshold=roi_threshold,
                n_volumes=n_dwi,
            )
            save_image_metrics(image_metrics, metrics_dir)
            metrics, metrics_roi = primary_metrics(image_metrics)
            logging.info("Metrics (full image, clip): %s", metrics)
            logging.info(
                "ROI mask: original > %s, %s voxels (%.1f%%)",
                roi_threshold,
                f"{image_metrics['roi_voxels']:,}",
                image_metrics["roi_pct"],
            )
            logging.info("Metrics (ROI, clip): %s", metrics_roi)
            if wandb_run is not None:
                wandb.log(
                    {
                        "reconstruct/metrics_mse": metrics["mse"],
                        "reconstruct/metrics_ssim": metrics["ssim"],
                        "reconstruct/metrics_psnr": metrics["psnr"],
                        "reconstruct/metrics_roi_mse": metrics_roi["mse"],
                        "reconstruct/metrics_roi_ssim": metrics_roi["ssim"],
                        "reconstruct/metrics_roi_psnr": metrics_roi["psnr"],
                    }
                )

            if gt_full01_xyzv is not None and getattr(
                settings.reconstruct, "compute_dti", True
            ):
                try:
                    dti = evaluate_dti_canonical(
                        recon_native_xyzv,
                        gt_full01_xyzv,
                        getattr(data_loader, "norm_params_", None),
                        gtab.bvals,
                        gtab.bvecs,
                        nb0=nb0,
                        roi_threshold=getattr(
                            settings.reconstruct, "metrics_roi_threshold", 0.02
                        ),
                    )
                    save_dti_metrics(dti, metrics_dir)
                    logging.info("DTI metrics: %s", dti)
                except Exception as dti_exc:
                    logging.warning("DTI metrics skipped: %s", dti_exc)
                    save_dti_metrics(
                        {
                            "fa_mae": None,
                            "md_mae": None,
                            "ad_mae": None,
                            "rd_mae": None,
                            "dti_reference": "clean_gt",
                            "dti_skipped_reason": str(dti_exc),
                        },
                        metrics_dir,
                    )
            else:
                save_dti_metrics(
                    {
                        "fa_mae": None,
                        "md_mae": None,
                        "ad_mae": None,
                        "rd_mae": None,
                        "dti_reference": "self_reference_noisy"
                        if not clean_reference
                        else "clean_gt",
                        "dti_skipped_reason": "no_clean_gt_or_compute_dti_false",
                    },
                    metrics_dir,
                )
            metrics_policy = canonical_metrics_policy(
                reference_name="clean_gt"
                if clean_reference
                else "self_reference_noisy",
                roi_threshold=roi_threshold,
                ignored_flags=legacy_rescale_flags(settings.reconstruct),
            )
            save_run_manifest(
                out_dir=metrics_dir,
                seed=seed,
                reproducible=reproducible,
                runtime_device=str(settings.reconstruct.device),
                config={
                    "dataset": dataset,
                    "architecture": "mds2s",
                    "num_volumes": n_dwi,
                    "num_b0s": nb0,
                    "n_preds": int(settings.reconstruct.n_preds),
                    "mc_dropout": mc_dropout,
                    "eval_layout": "xyzv",
                    "eval_crop": [int(v) for v in recon_native_xyzv.shape[:3]],
                    "checkpoint": checkpoint_path,
                },
                metrics_policy=metrics_policy,
            )

            if generate_images:
                logging.info("Generating images...")
                images_dir = os.path.join(settings.reconstruct.images_dir, run_leaf)
                if mc_dropout:
                    images_dir = os.path.join(images_dir, MC_DROPOUT_SUBDIR)
                os.makedirs(images_dir, exist_ok=True)
                logging.info(f"Saving images to: {images_dir}")
                # Figures index [slice, volume]; metrics already consumed the native array.
                denoised_zvxy = xyzv_to_zvxy(
                    apply_primary_postprocess(recon_native_xyzv)
                )
                ref_zvxy = xyzv_to_zvxy(ref_xyzv)
                noisy_zvxy = xyzv_to_zvxy(noisy_xyzv)
                wandb_images = []
                for i in range(n_dwi):
                    comparison_path = os.path.join(
                        images_dir, f"comparison_volume_{i}.png"
                    )
                    fully_compare_volumes(
                        original_volume=ref_zvxy,
                        noisy_volume=noisy_zvxy,
                        denoised_volume=denoised_zvxy,
                        file_name=comparison_path,
                        volume_idx=i,
                    )
                    if wandb_run is not None:
                        wandb_images.append(
                            wandb.Image(comparison_path, caption=f"Volume index {i}")
                        )
                if wandb_run is not None:
                    wandb.log({"reconstruct/comparison": wandb_images})

                single_path = os.path.join(images_dir, "single.png")
                visualize_single_volume(
                    denoised_zvxy,
                    file_name=single_path,
                    volume_idx=0,
                )
                noisy_path = os.path.join(images_dir, "noisy.png")
                visualize_single_volume(
                    noisy_zvxy,
                    file_name=noisy_path,
                    volume_idx=0,
                )

    finally:
        # Ensure wandb run is always finished, even if an exception occurs
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MDS2S baseline")
    parser.add_argument("--dataset", default="dbrain", choices=["dbrain", "stanford"])
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-reconstruct", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--nii-path", default=None)
    parser.add_argument("--bvecs-path", default=None)
    parser.add_argument("--reproducible", choices=["true", "false"], default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--noise-sigma", type=float, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mc-dropout", action="store_true")
    args = parser.parse_args()

    main(
        dataset=args.dataset,
        train=not args.skip_train,
        reconstruct=not args.skip_reconstruct,
        generate_images=not args.no_images,
        use_wandb=not args.no_wandb,
        seed_override=args.seed,
        nii_path_override=args.nii_path,
        bvecs_path_override=args.bvecs_path,
        device_override=args.device,
        num_epochs_override=args.num_epochs,
        noise_sigma_override=args.noise_sigma,
        checkpoint_override=args.checkpoint,
        mc_dropout_override=True if args.mc_dropout else None,
        reproducible_override=(
            None if args.reproducible is None else args.reproducible == "true"
        ),
    )
