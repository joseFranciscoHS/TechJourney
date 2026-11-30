import numpy as np
import torch
from tqdm import tqdm


# TODO: tech debt — MC dropout re-enables nn.Dropout only; revisit if the model gains other stochastic layers
def enable_mc_dropout(model: torch.nn.Module) -> int:
    """Re-enable dropout after ``model.eval()``; BatchNorm keeps its running statistics."""
    layers = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    for layer in layers:
        layer.train()
    return len(layers)


def reconstruct_dwis(
    model,
    data_loader,
    device,
    data_shape,
    mask_p=0.25,
    n_preds=10,
    mc_dropout=False,
):
    model.to(device)
    model.eval()
    if mc_dropout and enable_mc_dropout(model) == 0:
        raise ValueError("mc_dropout_no_dropout_layers")
    with torch.inference_mode():
        # reconstructed_dwis = []
        sum_preds = np.zeros(data_shape)
        for i, x in tqdm(enumerate(data_loader), desc="Reconstructing"):
            [x] = x
            x = x.to(device)
            idxs = list(range(i, (i + 1)))
            for j in range(n_preds):
                p_mtx = np.random.uniform(size=x.shape)
                mask = (p_mtx > mask_p).astype(np.double)
                mask = torch.tensor(mask).to(device, dtype=torch.float32)

                x_mask = x * mask

                reconstructed = model(x_mask)
                sum_preds[idxs, :, :, :] += (
                    reconstructed.squeeze().detach().cpu().numpy()
                )

        sum_preds = sum_preds / n_preds

    # Layout stays (Z, V, X, Y). Callers convert to (X, Y, Z, V) before metrics.
    return np.array(sum_preds)
