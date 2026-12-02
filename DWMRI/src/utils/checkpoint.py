import hashlib
import logging
import os

import torch


def save_checkpoint(
    model_state_dict,
    optimizer_state_dict,
    epoch,
    loss,
    best_loss,
    filename,
    scheduler_state_dict,
    scaler_state_dict=None,
):
    logging.info(f"Saving checkpoint to: {filename}")
    logging.debug(
        f"Checkpoint details - epoch: {epoch}, loss: {loss:.6f}, best_loss: {best_loss:.6f}"
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_state_dict,
        "optimizer_state_dict": optimizer_state_dict,
        "scheduler_state_dict": scheduler_state_dict,
        "scaler_state_dict": scaler_state_dict,
        "loss": loss,
        "best_loss": best_loss,
    }

    try:
        torch.save(checkpoint, filename)
        logging.info(f"Checkpoint saved successfully: {filename}")
    except Exception as e:
        logging.error(f"Failed to save checkpoint: {e}")
        raise


def _read_checkpoint(filename, device):
    # TODO: tech debt — weights_only=False trusts the file; only load checkpoints written by this repo
    return torch.load(filename, map_location=torch.device(device), weights_only=False)


def _model_state(checkpoint):
    state = checkpoint["model_state_dict"]
    if any(key.startswith("module.") for key in state):
        logging.info("Detected DataParallel checkpoint, removing 'module.' prefix")
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


def _sha256(path, chunk=1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model_for_inference(model, filename, device) -> dict:
    """Load reconstruction weights. A missing file or a key/shape mismatch raises."""
    if not filename or not os.path.isfile(filename):
        raise FileNotFoundError(
            f"checkpoint_missing {filename}: refusing to reconstruct with random weights"
        )
    checkpoint = _read_checkpoint(filename, device)
    model.load_state_dict(_model_state(checkpoint), strict=True)
    logging.info(
        "Loaded inference checkpoint %s epoch=%s best_loss=%s",
        filename,
        checkpoint["epoch"],
        checkpoint["best_loss"],
    )
    return {
        "path": os.path.abspath(filename),
        "epoch": int(checkpoint["epoch"]),
        "best_loss": float(checkpoint["best_loss"]),
        "sha256": _sha256(filename),
    }


def load_checkpoint(model, optimizer, filename, device="cuda", strict=True):
    """Resume training. A missing file starts from scratch; a bad file raises."""
    logging.info(f"Attempting to load checkpoint from: {filename}")
    if not os.path.isfile(filename):
        logging.info("No checkpoint at %s, starting training from scratch", filename)
        return model, optimizer, 0, None, None, float("inf")

    checkpoint = _read_checkpoint(filename, device)
    if model is not None:
        model.load_state_dict(_model_state(checkpoint), strict=strict)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    best_loss = checkpoint["best_loss"]
    scheduler_state_dict = checkpoint.get("scheduler_state_dict", None)
    scaler_state_dict = checkpoint.get("scaler_state_dict", None)
    logging.info(f"Checkpoint loaded successfully: {filename}")
    logging.info(
        f"Checkpoint details - epoch: {epoch}, loss: {loss:.6f}, best_loss: {best_loss:.6f}"
    )
    return (
        model,
        optimizer,
        epoch,
        scheduler_state_dict,
        scaler_state_dict,
        best_loss,
    )
