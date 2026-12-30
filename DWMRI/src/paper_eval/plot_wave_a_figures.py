#!/usr/bin/env python3
"""D-Brain v2 numeric figures and optional sampling schematic."""

import argparse
import math
from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_eval.paper_tables import (
    BACKBONES,
    DIMENSIONS,
    KS,
    MAIN_IDS,
    ROOT,
    SIGMA_METHODS,
    SIGMAS,
    TABLE,
    load_table,
    rgs_id,
)

OUT = ROOT / "paper" / "figures"
METHODS = (
    "Noisy input",
    "MP-PCA",
    "Patch2Self",
    "MD-S2S",
    "DRCNet-Hybrid-RGS",
    "Restormer-Hybrid-RGS",
)
STYLES = dict(
    zip(
        METHODS,
        (
            ("#555555", "x"),
            ("#1f77b4", "o"),
            ("#bc5100", "s"),
            ("#248428", "^"),
            ("#d62728", "D"),
            ("#9467bd", "v"),
        ),
    )
)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _quality_plot(series, x, xlabel, out, stem, *, operating_point=None, legacy=False):
    panels = (("psnr_roi", "PSNR-ROI (dB)"), ("fa_mae", "FA-MAE"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, (metric, ylabel) in zip(axes, panels):
        _plot_series(ax, series, x, xlabel, metric, ylabel, operating_point)
    _save(fig, out / f"{stem}_two_panel.png")
    if legacy:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        _plot_series(ax, series, x, xlabel, *panels[0], operating_point)
        _save(fig, out / f"{stem}_psnr_roi.png")


def _plot_series(ax, series, x, xlabel, metric, ylabel, operating_point):
    for label, rows in series.items():
        color, marker = STYLES[label]
        ax.plot(
            x,
            [float(row[metric]) for row in rows],
            color=color,
            marker=marker,
            label=label,
            linewidth=1.6,
        )
    if operating_point is not None:
        ax.axvline(operating_point, color="0.5", linestyle=":", zorder=0)
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=x)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)


def plot_sigma(table, out=OUT, *, legacy=False):
    tags = [f"s{int(Decimal(sigma) * 100):03}" for sigma in SIGMAS]
    series = {
        label: [table[f"{prefix}_{tag}"] for tag in tags]
        for label, prefix in zip(METHODS, SIGMA_METHODS)
    }
    _quality_plot(
        series,
        tuple(map(float, SIGMAS)),
        r"Rician noise level $\sigma$",
        out,
        "sigma_robustness",
        legacy=legacy,
    )


def plot_k_sweep(table, out=OUT, *, legacy=False):
    series = {
        f"{name}-Hybrid-RGS": [table[rgs_id(name, k)] for k in KS] for name in BACKBONES
    }
    _quality_plot(
        series,
        KS,
        r"Input subset size $K$",
        out,
        "k_sweep",
        operating_point=16,
        legacy=legacy,
    )


def pareto_data(table):
    """Return measured Hybrid RGS points and untimed quality references."""
    points = []
    for key, label, family in DIMENSIONS:
        row = table[key]
        raw_time = row["sec_per_volume"]
        if not raw_time:
            continue
        seconds = float(raw_time)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{key}: invalid measured inference time {seconds}")
        points.append((label, family, seconds, float(row["psnr_roi"])))
    references = {
        label: float(table[key]["psnr_roi"])
        for key, label in zip(MAIN_IDS[1:4], METHODS[1:4])
    }
    return points, references


def plot_pareto(table, out=OUT):
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    points, references = pareto_data(table)
    for label, psnr in references.items():
        ax.axhline(
            psnr,
            linestyle="--",
            linewidth=1,
            color=STYLES[label][0],
            label=f"{label} (time unavailable)",
            alpha=0.8,
        )
    styles = {"Volumetric": ("#b62f41", "o"), "Slice-wise": ("#167473", "D")}
    seen = set()
    for label, family, sec, psnr in points:
        color, marker = styles[family]
        ax.scatter(
            sec,
            psnr,
            color=color,
            marker=marker,
            s=48,
            zorder=3,
            label=family if family not in seen else None,
        )
        seen.add(family)
        right = label not in {"Restormer-2D", "Restormer3D (large)"}
        dy = -10 if label in {"DRCNet3D", "Restormer3D (large)"} else 6
        ax.annotate(
            label,
            (sec, psnr),
            textcoords="offset points",
            xytext=(5 if right else -5, dy),
            ha="left" if right else "right",
            fontsize=8,
        )
    ax.set(
        xscale="log",
        xlabel="Measured inference time per target volume (s)",
        ylabel="PSNR-ROI (dB)",
        title=r"D-Brain accuracy vs. cost ($K=16$, $\sigma=0.10$)",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    _save(fig, out / "accuracy_cost_pareto.png")


def plot_rgs_vs_sequential(out=OUT) -> None:
    """Schematic: sequential windows leave gaps; RGS covers all targets over training."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.2), dpi=200)
    g = 16  # illustrative shell size
    k = 5
    rng = np.random.default_rng(0)

    # Sequential: sliding windows of K consecutive indices
    ax = axes[0]
    ax.set_title("Sequential $K$-windows", fontsize=11)
    ax.set_xlim(-0.5, g - 0.5)
    ax.set_ylim(-0.8, 5.4)
    ax.set_yticks([])
    ax.set_xlabel("Gradient index", fontsize=10)
    from utils.sequential_windows import sequential_edge_targets

    never_target = set(int(v) for v in sequential_edge_targets(g, k, k - 1))
    for row, start in enumerate(range(0, g - k + 1, 2)):
        xs = list(range(start, start + k))
        target = start + k - 1
        for x in xs:
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.4, row), 0.8, 0.7, facecolor="#a6cee3", edgecolor="#333"
                )
            )
        ax.add_patch(
            plt.Rectangle(
                (target - 0.4, row), 0.8, 0.7, facecolor="#e31a1c", edgecolor="#333"
            )
        )
    for i in never_target:
        ax.plot(i, -0.25, "x", color="black", markersize=8)
    fig.text(
        0.01,
        0.01,
        "Red = target slot;  × = never a target;  each sequential row has $K=5$ channels",
        ha="left",
        va="bottom",
        fontsize=9,
    )

    # RGS: random subsets; each index is target equally often over many draws
    ax = axes[1]
    ax.set_title("Random gradient subsets (RGS)", fontsize=11)
    ax.set_xlim(-0.5, g - 0.5)
    ax.set_ylim(-0.5, 4.5)
    ax.set_yticks([])
    ax.set_xlabel("Gradient index", fontsize=10)
    counts = np.zeros(g)
    for row in range(5):
        idxs = rng.choice(g, size=k, replace=False)
        target = idxs[-1]
        counts[target] += 1
        for x in idxs:
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.4, row), 0.8, 0.7, facecolor="#b2df8a", edgecolor="#333"
                )
            )
        ax.add_patch(
            plt.Rectangle(
                (target - 0.4, row), 0.8, 0.7, facecolor="#e31a1c", edgecolor="#333"
            )
        )
    ax.text(
        0.50,
        -0.28,
        "Every direction can be the target over training",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )

    fig.suptitle(r"Sampling coverage for fixed $K\ll G$ (schematic)", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.16)
    fig.savefig(
        out / "rgs_vs_sequential_schematic.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Also write legacy single-panel figures and the schematic.",
    )
    args = parser.parse_args()
    table = load_table(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_sigma(table, args.out, legacy=args.legacy)
    plot_k_sweep(table, args.out, legacy=args.legacy)
    plot_pareto(table, args.out)
    if args.legacy:
        plot_rgs_vs_sequential(args.out)


if __name__ == "__main__":
    main()
