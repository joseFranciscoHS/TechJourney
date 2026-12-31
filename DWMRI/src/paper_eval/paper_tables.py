"""Render the six D-Brain tables from the versioned protocol-v2 CSV."""

import argparse
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "tier0b_results"
TABLE = RESULTS / "dbrain_v2_table.csv"
SSIM_REPORT = RESULTS / "ssim_mask_split.json"
TEX = ROOT / "paper" / "Sepulveda_dwmri_restormer.tex"
SIGMAS = ("0.05", "0.10", "0.15", "0.20")
KS = (5, 10, 16, 24, 30)
BACKBONES = ("DRCNet", "Restormer")
SIGMA_METHODS = (
    "noisy",
    "mppca",
    "p2s",
    "mds2s",
    "drcnet_rgs_k16",
    "restormer_rgs_k16",
)
MAIN_IDS = tuple(f"{name}_s010" for name in SIGMA_METHODS)
DIMENSIONS = (
    (MAIN_IDS[4], "DRCNet3D", "Volumetric"),
    ("plain_cnn_2d_k16", "Plain-CNN-2D", "Slice-wise"),
    ("res_cnn_2d_k16", "Res-CNN-2D", "Slice-wise"),
    ("restormer_2d_k16", "Restormer-2D", "Slice-wise"),
    (MAIN_IDS[5], "Restormer3D", "Volumetric"),
    ("restormer3d_large_k16", "Restormer3D (large)", "Volumetric"),
)
FORMATS = {
    "psnr": (2, 1),
    "ssim": (4, 1),
    "mse": (5, 1),
    "psnr_roi": (2, 1),
    "ssim_roi": (4, 1),
    "ssim_in_mask": (4, 1),
    "mse_roi": (5, 1),
    "fa_mae": (4, 1),
    "md_mae_mm2_s": (2, 100000),
    "n_params": (3, Decimal("0.000001")),
    "sec_per_volume": (1, 1),
}
MAXIMIZE = {"psnr", "psnr_roi", "ssim", "ssim_roi", "ssim_in_mask"}
RULE = r"      \midrule" + "\n"


def load_table(path=TABLE):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    table = {row["id"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f"duplicate IDs in {path}")
    return table


def fmt(value, digits, scale=1):
    """Round half-up once, directly from the source decimal."""
    scaled = Decimal(str(value)) * Decimal(scale)
    return str(scaled.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def rgs_id(name, k):
    return f"{name.lower()}_rgs_k{k}" + ("_s010" if k == 16 else "")


def with_in_mask(table, path=SSIM_REPORT):
    """Copy of the table with in-mask SSIM on the rows of tab:3d_vs_2d."""
    doc = json.loads(path.read_text(encoding="utf-8"), parse_float=str)
    split = {row["id"]: row for row in doc["architectures"]}
    if split.keys() != {key for key, *_ in DIMENSIONS}:
        raise ValueError(f"architecture_ids_mismatch {sorted(split)}")
    merged = dict(table)
    for row_id, row in split.items():
        source = table[row_id]
        if float(row["ssim_roi"]) != float(source["ssim_roi"]):
            raise ValueError(f"architecture_ssim_mismatch {row_id}")
        if doc["roi_voxels"] != int(source["roi_voxels"]):
            raise ValueError(f"architecture_roi_mismatch {row_id}")
        merged[row_id] = {**source, "ssim_in_mask": row["ssim_in_mask"]}
    return merged


def display(row, metric):
    raw = row[metric]
    if not raw:
        return "--"
    digits, scale = FORMATS[metric]
    if row["id"] == "restormer3d_large_k16" and metric == "n_params":
        digits = 2
    return fmt(raw, digits, scale)


def bold_ids(table, metric, eligible):
    values = {row_id: display(table[row_id], metric) for row_id in eligible}
    values = {
        row_id: Decimal(value) for row_id, value in values.items() if value != "--"
    }
    if not values:
        return set()
    best = (max if metric in MAXIMIZE else min)(values.values())
    return {row_id for row_id, value in values.items() if value == best}


def line(*cells):
    return "      " + " & ".join(cells) + r" \\" + "\n"


def bold(value):
    return rf"\textbf{{{value}}}"


def cells(table, row_id, metrics, *, eligible=(), ranked=None):
    for metric in metrics:
        value = display(table[row_id], metric)
        if (ranked is None or metric in ranked) and row_id in bold_ids(
            table, metric, eligible
        ):
            value = bold(value)
        yield value


def main_rows(table):
    metrics = (
        "psnr",
        "ssim",
        "mse",
        "psnr_roi",
        "mse_roi",
        "fa_mae",
        "md_mae_mm2_s",
        "sec_per_volume",
    )
    body = "".join(
        line(table[key]["label"], *cells(table, key, metrics, eligible=MAIN_IDS[2:]))
        for key in MAIN_IDS
    )
    for name in BACKBONES:
        if name == "DRCNet":
            body += RULE
        key = f"{name.lower()}_supervised_s010"
        body += line(
            *(
                rf"\textit{{{value}}}"
                for value in (table[key]["label"], *cells(table, key, metrics))
            )
        )
    return body


def objective_rows(table):
    ids = (
        "drcnet_angular_only_k16",
        "drcnet_spatial_only",
        "drcnet_seq_k16",
        MAIN_IDS[4],
    )
    metrics = ("psnr_roi", "ssim_roi", "fa_mae", "md_mae_mm2_s", "sec_per_volume")
    tick = r"\checkmark"
    flags = (
        (tick, "--", tick),
        ("--", tick, "--"),
        (tick, tick, "--"),
        (tick, tick, tick),
    )
    return "".join(
        line(
            table[key]["label"].replace("-Hybrid-RGS", " Hybrid RGS"),
            *axes,
            *cells(table, key, metrics, eligible=ids),
        )
        for key, axes in zip(ids, flags)
    )


def sampling_rows(table):
    metrics = ("psnr_roi", "fa_mae", "n_params", "sec_per_volume")
    ranked = metrics[:2]
    body = ""
    for name in BACKBONES:
        ids = (f"{name.lower()}_seq_k16", rgs_id(name, 16))
        for key, mode in zip(ids, ("Sequential", "RGS")):
            body += line(
                name,
                f"{mode}, $K=16$",
                *cells(table, key, metrics, eligible=ids, ranked=ranked),
            )
    body += RULE
    for name in BACKBONES:
        ids = tuple(rgs_id(name, k) for k in KS)
        for k, key in zip(KS, ids):
            body += line(
                name,
                f"RGS, $K={k}$",
                *cells(table, key, metrics, eligible=ids, ranked=ranked),
            )
    return body


def dimensionality_rows(table):
    table = with_in_mask(table)
    metrics = (
        "psnr_roi",
        "ssim_roi",
        "ssim_in_mask",
        "fa_mae",
        "md_mae_mm2_s",
        "n_params",
        "sec_per_volume",
    )
    ids = tuple(key for key, *_ in DIMENSIONS)
    return "".join(
        (RULE if i == 3 else "")
        + line(name, processing, *cells(table, key, metrics, eligible=ids))
        for i, (key, name, processing) in enumerate(DIMENSIONS)
    )


def sigma_rows(table):
    body = ""
    for sigma in SIGMAS:
        ids = tuple(f"{name}_s{int(Decimal(sigma) * 100):03}" for name in SIGMA_METHODS)
        winners = bold_ids(table, "psnr_roi", ids)
        values = []
        for key in ids:
            psnr = display(table[key], "psnr_roi")
            values.append(
                f"{bold(psnr) if key in winners else psnr} ({display(table[key], 'fa_mae')})"
            )
        body += line(sigma, *values)
    return body


def film_rows(table):
    metrics = (
        "psnr",
        "psnr_roi",
        "fa_mae",
        "md_mae_mm2_s",
        "n_params",
        "sec_per_volume",
    )
    body = []
    for name in BACKBONES:
        base, film = (
            table[key] for key in (rgs_id(name, 16), f"{name.lower()}_film_k16")
        )
        for row, label in ((base, "Baseline RGS"), (film, "FiLM")):
            body.append(
                line(
                    name,
                    label,
                    *(display(row, metric) for metric in metrics[:4]),
                    fmt(row["n_params"], 0, Decimal("0.001")) + "K",
                    display(row, "sec_per_volume") + " s",
                )
            )
        values = []
        for metric in metrics:
            a, b = Decimal(base[metric]), Decimal(film[metric])
            value = b - a
            if metric in MAXIMIZE:
                values.append(f"${Decimal(fmt(value, 2)):+.2f}$")
            else:
                values.append(rf"${Decimal(fmt(100 * value / a, 1)):+.1f}\%$")
        body.append(line(name, r"$\Delta$ FiLM $-$ baseline", *values))
        if name == "DRCNet":
            body.append(RULE)
    return "".join(body)


GENERATORS = {
    "tab:main_comparison": main_rows,
    "tab:objective_controlled_ablation": objective_rows,
    "tab:sampling_ablations": sampling_rows,
    "tab:3d_vs_2d": dimensionality_rows,
    "tab:sigma_sweep": sigma_rows,
    "tab:film_ablation": film_rows,
}


def replace_block(tex, label, body):
    begin, end = f"% BEGIN AUTO {label}\n", f"% END AUTO {label}\n"
    if tex.count(begin) != 1 or tex.count(end) != 1:
        raise ValueError(f"auto_block_not_unique {label}")
    head, rest = tex.split(begin)
    _, ending = rest.split(end)
    return head + begin + body + end + ending


def render_tables(tex, table):
    for label, generator in GENERATORS.items():
        tex = replace_block(tex, label, generator(table))
    return tex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--csv", type=Path, default=TABLE)
    args = parser.parse_args()
    original = args.tex.read_text(encoding="utf-8")
    rendered = render_tables(original, load_table(args.csv))
    if args.check and rendered != original:
        parser.exit(1, "D-Brain tables differ from the v2 CSV; run with --write.\n")
    if args.write and rendered != original:
        args.tex.write_text(rendered, encoding="utf-8")
    print(f"{len(GENERATORS)} tables match {args.csv}")


if __name__ == "__main__":
    main()
