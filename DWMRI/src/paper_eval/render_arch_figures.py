#!/usr/bin/env python3
"""Render Hybrid RGS backbone architecture schematics (Methods-faithful).

Matches paper/figures/prompts/arch_*.md topology/labels. Outputs PNG+SVG
under paper/figures/ for LaTeX includegraphics. Replace with Paper Banana
exports using the same filenames if preferred.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "paper" / "figures"

C_BLOCK = "#D6EAF8"
C_PROC = "#FDEBD0"
C_DEC = "#D5F5E3"
C_LATENT = "#E8DAEF"
C_FILM = "#FCF3CF"
C_EDGE = "#2C3E50"
C_SKIP = "#7F8C8D"
C_NOTE = "#34495E"


def _setup(figsize=(4.2, 9.5)):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def _box(ax, x, y, w, h, text, facecolor=C_BLOCK, fontsize=8):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.1,
        edgecolor=C_EDGE,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=C_EDGE,
        linespacing=1.15,
    )
    return (x, y - h / 2), (x, y + h / 2)


def _arrow(ax, p_from, p_to, color=C_EDGE, lw=1.2, connectionstyle="arc3,rad=0"):
    ax.add_patch(
        FancyArrowPatch(
            p_from,
            p_to,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=lw,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def _vchain(ax, nodes, x=5.0):
    centers, bottoms, tops = [], [], []
    for y, h, text, color, fs in nodes:
        bot, top = _box(ax, x, y, 5.6, h, text, facecolor=color, fontsize=fs)
        centers.append((x, y))
        bottoms.append(bot)
        tops.append(top)
    for i in range(len(nodes) - 1):
        _arrow(ax, bottoms[i], (bottoms[i][0], tops[i + 1][1] + 0.02))
    return centers


def _save(fig, path: Path) -> None:
    fig.tight_layout(pad=0.3)
    fig.savefig(
        path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white"
    )
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_drcnet3d(path: Path) -> None:
    fig, ax = _setup((5.4, 7.6))
    ax.set_ylim(2.3, 16.2)
    ax.text(
        5,
        15.7,
        "DRCNet3D Architecture",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=C_EDGE,
    )
    nodes = [
        (14.7, 0.72, "Input\n$K$ ch", C_BLOCK, 10),
        (13.75, 0.62, "Conv3d  $3{\\times}3{\\times}3$", C_BLOCK, 9.5),
        (12.8, 0.78, "Conv3d  $2{\\times}2{\\times}2$\nstride 2", C_BLOCK, 9.5),
        (11.85, 0.55, "FiLM (optional)", C_FILM, 9.5),
        (
            10.55,
            1.25,
            "RCDB  $\\times 4$ iter\nGRU gates $u_t$, $r_t$\nFactorized $3{\\times}1{\\times}1$,\n$1{\\times}3{\\times}1$, $1{\\times}1{\\times}3$",
            C_PROC,
            9,
        ),
        (9.2, 0.78, "ConvTranspose3d\n$2{\\times}2{\\times}2$ stride 2", C_BLOCK, 9.5),
        (8.25, 0.55, "FiLM (optional)", C_FILM, 9.5),
        (7.4, 0.58, "Concat w/ skip", C_BLOCK, 9.5),
        (6.55, 0.52, "Conv3d  $1{\\times}1{\\times}1$", C_BLOCK, 9.5),
        (5.75, 0.52, "Conv3d  $3{\\times}3{\\times}3$", C_BLOCK, 9.5),
        (4.95, 0.55, "PReLU / Sigmoid", C_BLOCK, 9.5),
        (4.1, 0.62, "Output\n$1$ ch", C_BLOCK, 10),
    ]
    centers = _vchain(ax, nodes, x=4.2)
    ax.text(
        7.85,
        11.85,
        "$[\\cos_x,\\cos_y,$\n$\\cos_z,b_{\\mathrm{norm}}]$",
        fontsize=8,
        color=C_NOTE,
        ha="left",
        va="center",
    )
    ax.plot(
        [
            centers[1][0] + 2.8,
            centers[1][0] + 2.9,
            centers[7][0] + 2.9,
            centers[7][0] + 2.8,
        ],
        [centers[1][1], centers[1][1], centers[7][1], centers[7][1]],
        color=C_SKIP,
        lw=1.0,
    )
    _arrow(
        ax,
        (centers[1][0] + 2.9, centers[1][1]),
        (centers[7][0] + 2.9, centers[7][1]),
        color=C_SKIP,
        lw=1.0,
    )
    ax.text(8.55, 10.5, "skip", fontsize=8, color=C_SKIP, rotation=90, va="center")
    ax.text(
        5,
        2.85,
        "Feature width $\\approx 32$ maps\nNo residual from input to output",
        ha="center",
        va="center",
        fontsize=8.5,
        color=C_NOTE,
    )
    _save(fig, path)


def render_restormer(path: Path, *, is_3d: bool) -> None:
    title = "Restormer3D" if is_3d else "Restormer-2D"
    down_lbl = (
        "Down $2\\times$\n(strided Conv3d)"
        if is_3d
        else "Down $2\\times$\n(PixelUnshuffle)"
    )
    up_lbl = (
        "Up $2\\times$\n(ConvTranspose3d)" if is_3d else "Up $2\\times$\n(PixelShuffle)"
    )
    mdta = "MDTA+GDFN (3D)" if is_3d else "MDTA+GDFN (2D)"
    slice_note = "" if is_3d else "\nSlice-wise 2D processing"

    fig, ax = plt.subplots(figsize=(6.8, 7.2), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(
        7,
        13.5,
        title,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=C_EDGE,
    )

    def box(x, y, w, h, text, fc=C_BLOCK, fs=8):
        _box(ax, x, y, w, h, text, facecolor=fc, fontsize=fs)

    box(3.0, 12.2, 3.2, 0.7, "Input  $K$ ch")
    box(3.0, 11.2, 3.2, 0.65, "Patch Embed")
    box(3.0, 10.1, 3.2, 0.95, f"Enc L1  $N=1$, $h=1$\n12 ch\n{mdta}", C_BLOCK, 7)
    box(3.0, 8.9, 3.0, 0.7, down_lbl, C_BLOCK, 7)
    box(3.0, 7.7, 3.2, 0.95, "Enc L2  $N=2$, $h=2$\n24 ch", C_BLOCK, 7)
    if is_3d:
        box(5.5, 7.7, 1.4, 0.5, "FiLM", C_FILM, 7)
    box(3.0, 6.5, 3.0, 0.7, down_lbl, C_BLOCK, 7)
    box(3.0, 5.2, 3.2, 0.95, "Latent  $N=2$\n48 ch", C_LATENT, 7)
    if is_3d:
        box(5.5, 5.2, 1.4, 0.5, "FiLM", C_FILM, 7)

    box(10.5, 6.5, 3.0, 0.7, up_lbl, C_DEC, 7)
    box(10.5, 7.7, 3.2, 0.95, "Dec L2  $N=2$\n$h=2$", C_DEC, 7)
    if is_3d:
        box(8.2, 7.7, 1.4, 0.5, "FiLM", C_FILM, 7)
    box(10.5, 8.9, 3.0, 0.7, up_lbl, C_DEC, 7)
    box(10.5, 10.1, 3.2, 0.95, "Dec L1  $N=1$\n$h=1$", C_DEC, 7)
    box(10.5, 11.2, 3.2, 0.65, "Refine  $N=2$", C_DEC, 7)
    box(10.5, 12.2, 3.4, 0.7, "Conv+PReLU\n$\\gamma\\cdot x+\\beta$", C_BLOCK, 7)
    box(10.5, 13.15, 3.0, 0.55, "Output  $1$ ch", C_BLOCK, 7.5)

    for y0, y1 in [
        (11.85, 11.55),
        (10.85, 10.6),
        (9.6, 9.25),
        (8.55, 8.2),
        (7.2, 6.85),
        (6.15, 5.7),
    ]:
        _arrow(ax, (3.0, y0), (3.0, y1))
    _arrow(ax, (4.6, 5.2), (9.0, 6.5), connectionstyle="arc3,rad=-0.15")
    for y0, y1 in [
        (6.85, 7.2),
        (8.2, 8.55),
        (9.25, 9.6),
        (10.6, 10.85),
        (11.55, 11.85),
        (12.55, 12.85),
    ]:
        _arrow(ax, (10.5, y0), (10.5, y1))
    _arrow(
        ax,
        (4.6, 10.1),
        (8.9, 10.1),
        color=C_SKIP,
        lw=1.0,
        connectionstyle="arc3,rad=-0.25",
    )
    _arrow(
        ax,
        (4.6, 7.7),
        (8.9, 7.7),
        color=C_SKIP,
        lw=1.0,
        connectionstyle="arc3,rad=-0.25",
    )
    ax.text(6.7, 10.35, "skip", fontsize=7, color=C_SKIP, ha="center")
    ax.text(6.7, 7.95, "skip", fontsize=7, color=C_SKIP, ha="center")
    if is_3d:
        ax.text(
            7.2,
            5.85,
            "$[\\cos_x,\\cos_y,\\cos_z,b_{\\mathrm{norm}}]$",
            fontsize=7,
            color=C_NOTE,
            ha="center",
        )
    ax.text(
        7,
        3.9,
        f"Widths $12\\rightarrow 24\\rightarrow 48$; blocks $(1,2,2)$; heads $(1,2,2)$"
        f"{slice_note}\nNo residual from input to output",
        ha="center",
        va="center",
        fontsize=7,
        color=C_NOTE,
    )
    ax.text(1.1, 10.1, "12 ch", fontsize=7, color=C_NOTE, ha="center")
    ax.text(1.1, 7.7, "24 ch", fontsize=7, color=C_NOTE, ha="center")
    ax.text(1.1, 5.2, "48 ch", fontsize=7, color=C_NOTE, ha="center")
    _save(fig, path)


def render_plain_cnn(path: Path) -> None:
    fig, ax = _setup((5.0, 5.6))
    ax.set_ylim(2.6, 12.4)
    ax.text(
        5,
        11.9,
        "Plain-CNN-2D",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=C_EDGE,
    )
    nodes = [
        (10.8, 0.72, "Input\n$K$ ch", C_BLOCK, 9.5),
        (
            9.55,
            0.78,
            "Conv2d  $3{\\times}3$\n$K \\rightarrow 32$,  PReLU",
            C_BLOCK,
            9,
        ),
        (
            8.2,
            0.78,
            "Conv2d  $3{\\times}3$\n$32 \\rightarrow 32$,  PReLU",
            C_BLOCK,
            9,
        ),
        (6.85, 0.78, "Conv2d  $3{\\times}3$\n$32 \\rightarrow 1$", C_BLOCK, 9),
        (5.5, 0.72, "Output\n$1$ ch", C_BLOCK, 9.5),
    ]
    _vchain(ax, nodes, x=4.0)
    ax.text(
        5,
        3.35,
        "No skip connections\nNo gating or recurrence\nNo attention\nSlice-wise 2D processing",
        ha="center",
        va="center",
        fontsize=8.5,
        color=C_NOTE,
        linespacing=1.35,
    )
    _save(fig, path)


def render_res_cnn(path: Path) -> None:
    fig, ax = _setup((5.2, 6.0))
    ax.set_ylim(2.9, 13.2)
    ax.text(
        5, 12.6, "Res-CNN-2D", ha="center", fontsize=12, fontweight="bold", color=C_EDGE
    )
    nodes = [
        (11.55, 0.72, "Input\n$K$ ch", C_BLOCK, 9.5),
        (
            10.35,
            0.7,
            "Embed  Conv2d  $3{\\times}3$\n$K \\rightarrow \\mathrm{dim}\\ ({\\approx}24)$",
            C_BLOCK,
            9,
        ),
        (
            8.7,
            1.2,
            "Residual blocks $\\times 2$\nConv–GELU–Conv\n$+$ residual shortcut",
            C_PROC,
            9,
        ),
        (
            7.05,
            0.7,
            "Proj  Conv2d  $3{\\times}3$\n$\\mathrm{dim} \\rightarrow 1$",
            C_BLOCK,
            9,
        ),
        (5.85, 0.72, "Output\n$1$ ch", C_BLOCK, 9.5),
    ]
    centers = _vchain(ax, nodes, x=4.2)
    _arrow(
        ax,
        (centers[2][0] + 2.95, centers[2][1] - 0.35),
        (centers[2][0] + 2.95, centers[2][1] + 0.35),
        color=C_SKIP,
        lw=1.1,
        connectionstyle="arc3,rad=0.6",
    )
    ax.text(8.6, 8.7, "residual", fontsize=8, color=C_SKIP, ha="left")
    ax.text(
        5,
        3.7,
        "No attention\nSlice-wise 2D processing",
        ha="center",
        va="center",
        fontsize=8.5,
        color=C_NOTE,
        linespacing=1.35,
    )
    _save(fig, path)


def pipeline_labels():
    """Labels drawn on the Hybrid RGS pipeline figure; tests read this contract."""
    return {
        "loss_mask": r"$m_i = 1$",
        "target_name": "noisy target $y_t$",
        "forbidden": ("Ground Truth", r"$m_i = 0$", "observed pixels"),
    }


def sequential_marks(num_vols=16, num_input=5, target_channel=4):
    from utils.sequential_windows import sequential_edge_targets

    return [
        int(v) for v in sequential_edge_targets(num_vols, num_input, target_channel)
    ]


def diagram_specs():
    """Topology drawn for each backbone; compared with the model classes."""
    return {
        "drcnet3d": {
            "in_channels": "K",
            "out_channels": 1,
            "base_filters": 32,
            "film_layers": 2,
            "rcdb": 4,
        },
        "restormer3d": {
            "in_channels": "K",
            "out_channels": 1,
            "dim": 12,
            "num_blocks": (1, 2, 2),
            "heads": (1, 2, 2),
            "film_layers": 3,
        },
        "restormer2d": {
            "in_channels": "K",
            "out_channels": 1,
            "dim": 12,
            "num_blocks": (1, 2, 2),
            "heads": (1, 2, 2),
            "film_layers": 0,
        },
        "plain_cnn2d": {"in_channels": "K", "out_channels": 1, "conv_layers": 3},
        "res_cnn2d": {"in_channels": "K", "out_channels": 1, "residual_blocks": 2},
    }


def render_pipeline(path: Path) -> None:
    labels = pipeline_labels()
    # Draw near the printed width so box labels stay readable after LaTeX scaling.
    fig, ax = plt.subplots(figsize=(7.3, 6.6), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(6, 10.0, "Hybrid RGS training and inference", ha="center", fontsize=12)
    boxes = [
        (1.3, 8.15, "Sample target $t$\nand context $C_t$"),
        (3.7, 8.15, "Mask target\n" + labels["loss_mask"]),
        (6.1, 8.15, "Stack $z_t$\n$K$ channels"),
        (8.5, 8.15, "Denoiser $f_\\theta$"),
        (10.8, 8.15, "Loss on\n" + labels["loss_mask"]),
        (2.4, 3.55, "Fixed target $t$\n" + labels["target_name"]),
        (6.0, 3.55, "Resample $C_t$\nand masks"),
        (9.6, 3.55, "Average\npredictions"),
    ]
    for x, y, text in boxes:
        _box(ax, x, y, 2.15, 1.55, text, fontsize=9)
    ax.text(6, 6.35, "Training: loss only on masked voxels", ha="center", fontsize=10)
    ax.text(
        6,
        1.55,
        "Inference: target stays fixed; context is resampled",
        ha="center",
        fontsize=10,
    )
    _save(fig, path)


def render_sequential(path: Path) -> None:
    from paper_eval.plot_wave_a_figures import plot_rgs_vs_sequential

    plot_rgs_vs_sequential(path.parent)
    generated = path.parent / "rgs_vs_sequential_schematic.png"
    if generated != path.with_suffix(".png"):
        path.with_suffix(".png").write_bytes(generated.read_bytes())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    render_drcnet3d(OUT / "arch_drcnet3d")
    render_restormer(OUT / "arch_restormer3d", is_3d=True)
    render_restormer(OUT / "arch_restormer2d", is_3d=False)
    render_plain_cnn(OUT / "arch_plain_cnn2d")
    render_res_cnn(OUT / "arch_res_cnn2d")
    render_pipeline(OUT / "hybrid_rgs_description")
    render_sequential(OUT / "rgs_vs_sequential_schematic")
    copies = {
        "arch_drcnet3d.png": "paperbanana-arch_drcnet3d.png",
        "arch_restormer3d.png": "paperbanana-arch_restormer3d.png",
        "arch_restormer2d.png": "paperbanana-arch_restormer2d.png",
        "arch_plain_cnn2d.png": "paperbanana-arch_plain_cnn2d.png",
        "arch_res_cnn2d.png": "paperbanana-arch_res_cnn2d.png",
        "rgs_vs_sequential_schematic.png": "paperbanana-rgs_vs_sequential_schematic.png",
    }
    for src, dest in copies.items():
        (OUT / dest).write_bytes((OUT / src).read_bytes())
    for name in (
        "arch_drcnet3d",
        "arch_restormer3d",
        "arch_restormer2d",
        "arch_plain_cnn2d",
        "arch_res_cnn2d",
        "hybrid_rgs_description",
        "rgs_vs_sequential_schematic",
    ):
        print((OUT / f"{name}.png").stat().st_size, name)


if __name__ == "__main__":
    main()
