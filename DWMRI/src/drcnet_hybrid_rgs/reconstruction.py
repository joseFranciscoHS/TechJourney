import logging

import numpy as np
import torch
from tqdm import tqdm

from utils.sequential_windows import sequential_target_orders


def _orientation_info_from_order(order, bvecs, bvals, device, batch_size):
    if bvecs is None or bvals is None:
        return None
    order = np.asarray(order, dtype=np.int64)
    bvals_max = float(np.max(bvals))
    if bvals_max <= 0:
        bvals_max = 1.0
    orientation_np = np.column_stack([bvecs[order], bvals[order] / bvals_max]).astype(
        np.float32
    )
    return (
        torch.from_numpy(orientation_np)
        .to(device=device)
        .unsqueeze(0)
        .expand(batch_size, -1, -1)
    )


def reconstruct_dwis_rgs(
    model,
    data,
    device,
    mask_p=0.3,
    n_preds=10,
    n_context=10,
    target_channel=9,
    num_input=10,
    seed=None,
    pred_chunk_size=None,
    bvecs=None,
    bvals=None,
    objective_mode="hybrid",
):
    """
    RGS–Hybrid inference: for each gradient index ``k``, Monte-Carlo average over
    random (K-1)-tuples of context indices with volume ``k`` fixed at ``target_channel``.

    Matches training when ``target_channel`` is the masked slot (e.g. 9 of 10) and
    training used random K-subsets from the full shell.

    Args:
        data: (Vols, X, Y, Z) full noisy shell on CPU (float tensor or numpy).
        n_context: outer MC passes (random 9-tuples + k).
        n_preds: inner spatial Bernoulli mask passes per context.
        target_channel: 0-based index where volume ``k`` is placed (must be ``num_input - 1`` for parity with "K-th draw" training).
        num_input: K (must match model input channels).

        pred_chunk_size: Optional micro-batch size for parallel spatial-mask
            predictions inside each context. If None, uses n_preds.

    Returns:
        Reconstructed array (Vols, X, Y, Z).
    """
    objective_mode = str(objective_mode).lower()
    if objective_mode not in {"hybrid", "angular", "spatial"}:
        raise ValueError(
            f"objective_mode must be one of hybrid/angular/spatial, got {objective_mode!r}"
        )
    logging.info(
        f"RGS reconstruction: objective_mode={objective_mode}, mask_p={mask_p}, "
        f"n_context={n_context}, n_preds={n_preds}, target_channel={target_channel}, K={num_input}"
    )
    rng = np.random.default_rng(seed)

    if isinstance(data, np.ndarray):
        data_t = torch.from_numpy(data.astype(np.float32))
    else:
        data_t = data.float()

    num_vols, x_size, y_size, z_size = data_t.shape
    spatial_dims = (x_size, y_size, z_size)
    if objective_mode == "hybrid" and num_input != target_channel + 1:
        logging.warning(
            f"target_channel={target_channel} with K={num_input}: typical parity uses "
            f"target_channel=K-1 (last slot = masked volume)."
        )
    if objective_mode == "angular" and num_input >= num_vols:
        raise ValueError(
            f"angular objective requires K={num_input} to be smaller than shell size G={num_vols}"
        )
    if objective_mode == "spatial" and num_input != 1:
        raise ValueError(f"spatial objective requires K=1, got K={num_input}")

    if n_preds < 1:
        raise ValueError(f"n_preds must be >= 1, got {n_preds}")
    if n_context < 1:
        raise ValueError(f"n_context must be >= 1, got {n_context}")
    if pred_chunk_size is None:
        pred_chunk_size = n_preds
    pred_chunk_size = int(pred_chunk_size)
    if pred_chunk_size < 1:
        raise ValueError(f"pred_chunk_size must be >= 1, got {pred_chunk_size}")

    sum_preds = np.zeros((num_vols, *spatial_dims), dtype=np.float32)
    denom = float(n_context * n_preds)

    model.to(device)
    model.eval()
    data_dev = data_t.to(device)

    mask_generator = None
    if seed is not None:
        mask_generator = torch.Generator(device=device)
        mask_generator.manual_seed(int(seed))

    with torch.inference_mode():
        for vol_k in tqdm(range(num_vols), desc="RGS volumes"):
            acc = torch.zeros(
                (x_size, y_size, z_size), device=device, dtype=torch.float32
            )
            others = [i for i in range(num_vols) if i != vol_k]
            if objective_mode == "angular":
                for _ in range(n_context):
                    order = rng.choice(others, size=num_input, replace=False)
                    stack = data_dev[order]
                    inp_b = stack.unsqueeze(0)
                    orientation_info = _orientation_info_from_order(
                        order, bvecs, bvals, device, 1
                    )
                    out = model(inp_b, orientation_info=orientation_info).squeeze(1)
                    acc = acc + out.squeeze(0)
                sum_preds[vol_k] = (acc / float(n_context)).detach().cpu().numpy()
                continue

            if objective_mode == "spatial":
                stack = data_dev[vol_k : vol_k + 1]
                done = 0
                while done < n_preds:
                    chunk = min(pred_chunk_size, n_preds - done)
                    masks = (
                        torch.rand(
                            (chunk, x_size, y_size, z_size),
                            device=device,
                            generator=mask_generator,
                        )
                        > mask_p
                    ).to(torch.float32)
                    inp_b = stack.unsqueeze(0).expand(chunk, -1, -1, -1, -1).clone()
                    inp_b[:, 0] = inp_b[:, 0] * masks
                    orientation_info = _orientation_info_from_order(
                        np.array([vol_k], dtype=np.int64), bvecs, bvals, device, chunk
                    )
                    out = model(inp_b, orientation_info=orientation_info).squeeze(1)
                    acc = acc + out.sum(dim=0)
                    done += chunk
                sum_preds[vol_k] = (acc / float(n_preds)).detach().cpu().numpy()
                continue

            for _ in range(n_context):
                ctx = rng.choice(others, size=num_input - 1, replace=False)
                order = np.concatenate([ctx, np.array([vol_k], dtype=np.int64)])
                stack = data_dev[order]
                done = 0
                while done < n_preds:
                    chunk = min(pred_chunk_size, n_preds - done)
                    masks = (
                        torch.rand(
                            (chunk, x_size, y_size, z_size),
                            device=device,
                            generator=mask_generator,
                        )
                        > mask_p
                    ).to(torch.float32)
                    # NOTE: clone() materializes an independent batch so each item can
                    # receive a different spatial mask on target_channel.
                    inp_b = stack.unsqueeze(0).expand(chunk, -1, -1, -1, -1).clone()
                    inp_b[:, target_channel] = inp_b[:, target_channel] * masks
                    orientation_info = _orientation_info_from_order(
                        order, bvecs, bvals, device, chunk
                    )
                    out = model(inp_b, orientation_info=orientation_info).squeeze(1)
                    acc = acc + out.sum(dim=0)
                    done += chunk
            sum_preds[vol_k] = (acc / denom).detach().cpu().numpy()

    logging.info(
        f"RGS reconstruction done. Min={sum_preds.min():.4f}, Max={sum_preds.max():.4f}, "
        f"Mean={sum_preds.mean():.4f}"
    )
    return sum_preds


def reconstruct_dwis_sequential_sliding_k(
    model,
    data,
    device,
    mask_p=0.3,
    n_preds=10,
    num_input=10,
    target_channel=9,
    seed=None,
    pred_chunk_size=None,
    bvecs=None,
    bvals=None,
    objective_mode="hybrid",
):
    """Sequential-K inference over the full shell.

    Every gradient index is reconstructed once. The masked target stays at
    ``target_channel``. Interior targets use the same window as training;
    edge targets use the nearest window that contains them.
    """
    objective_mode = str(objective_mode).lower()
    if objective_mode != "hybrid":
        raise ValueError(
            f"Sequential reconstruction supports only objective_mode='hybrid', got {objective_mode!r}"
        )

    if isinstance(data, np.ndarray):
        data_t = torch.from_numpy(data.astype(np.float32))
    else:
        data_t = data.float()

    num_vols, x_size, y_size, z_size = data_t.shape
    if num_input > num_vols:
        raise ValueError(f"num_input K={num_input} exceeds shell size G={num_vols}")
    if not (0 <= target_channel < num_input):
        raise ValueError(
            f"target_channel={target_channel} must be in [0, {num_input - 1}]"
        )
    if n_preds < 1:
        raise ValueError(f"n_preds must be >= 1, got {n_preds}")
    if pred_chunk_size is None:
        pred_chunk_size = n_preds
    pred_chunk_size = int(pred_chunk_size)
    if pred_chunk_size < 1:
        raise ValueError(f"pred_chunk_size must be >= 1, got {pred_chunk_size}")

    orders = sequential_target_orders(num_vols, num_input, target_channel)
    sum_preds = np.zeros((num_vols, x_size, y_size, z_size), dtype=np.float32)
    pred_counts = np.zeros((num_vols,), dtype=np.int64)
    data_dev = data_t.to(device)
    model.to(device)
    model.eval()
    mask_generator = None
    if seed is not None:
        mask_generator = torch.Generator(device=device)
        mask_generator.manual_seed(int(seed))

    with torch.inference_mode():
        for order in tqdm(orders, desc="Sequential-K targets"):
            stack = data_dev[order]
            global_target = int(order[target_channel])
            done = 0
            while done < n_preds:
                chunk = min(pred_chunk_size, n_preds - done)
                masks = (
                    torch.rand(
                        (chunk, x_size, y_size, z_size),
                        device=device,
                        generator=mask_generator,
                    )
                    > mask_p
                ).to(torch.float32)
                # NOTE: clone() is required because each batch item gets a different mask.
                inp_b = stack.unsqueeze(0).expand(chunk, -1, -1, -1, -1).clone()
                inp_b[:, target_channel] = inp_b[:, target_channel] * masks
                orientation_info = _orientation_info_from_order(
                    order, bvecs, bvals, device, chunk
                )
                out = model(inp_b, orientation_info=orientation_info).squeeze(1)
                sum_preds[global_target] += out.sum(dim=0).detach().cpu().numpy()
                pred_counts[global_target] += chunk
                done += chunk

    if not np.all(pred_counts == n_preds):
        raise RuntimeError(
            "sequential_coverage_incomplete "
            f"counts={pred_counts.tolist()} n_preds={n_preds}"
        )
    reconstructed = sum_preds / float(n_preds)
    logging.info(
        "Sequential-K reconstruction done. volumes=%d min=%.4f max=%.4f mean=%.4f",
        num_vols,
        float(reconstructed.min()),
        float(reconstructed.max()),
        float(reconstructed.mean()),
    )
    return reconstructed
