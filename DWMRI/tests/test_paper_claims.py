import re
from decimal import Decimal

import numpy as np
import pytest

from paper_eval.paper_claims import render_claims
from paper_eval.paper_tables import MAIN_IDS, SIGMA_METHODS, SIGMAS, TEX, load_table


@pytest.mark.parametrize("name, fragment", render_claims(load_table()).items())
def test_every_claim_is_in_tex(name, fragment):
    assert TEX.read_text().count(fragment) == 1, (name, fragment)


def test_no_stale_numbers():
    head, tail = TEX.read_text().split(
        r"\subsection{Generalization to Real Scanner Noise}"
    )
    body = head + tail[tail.index(r"\section{Discussion}") :]
    stale = ("26.93", "15.28", "28.44", "21.31", "23.43", "27.11", "26.60", "a.u.")
    assert not [
        item for item in stale if re.search(rf"(?<![\d.]){re.escape(item)}(?!\d)", body)
    ]


def test_noise_sweep_md_claim():
    table = load_table()
    for sigma in SIGMAS:
        tag = f"s{int(Decimal(sigma) * 100):03}"
        noisy = Decimal(table[f"noisy_{tag}"]["md_mae_mm2_s"])
        for method in SIGMA_METHODS[1:]:
            assert Decimal(table[f"{method}_{tag}"]["md_mae_mm2_s"]) >= noisy


def test_rankings_against_patch2self():
    rows = load_table()
    for tag in ("s005", "s010", "s015", "s020"):
        p2s = Decimal(rows[f"p2s_{tag}"]["psnr_roi"])
        rest = Decimal(rows[f"restormer_rgs_k16_{tag}"]["psnr_roi"])
        drc = Decimal(rows[f"drcnet_rgs_k16_{tag}"]["psnr_roi"])
        assert rest > p2s
        if tag in {"s005", "s015"}:
            assert drc < p2s
        assert Decimal(rows[f"drcnet_rgs_k16_{tag}"]["fa_mae"]) < Decimal(
            rows[f"p2s_{tag}"]["fa_mae"]
        )
        assert Decimal(rows[f"restormer_rgs_k16_{tag}"]["fa_mae"]) < Decimal(
            rows[f"p2s_{tag}"]["fa_mae"]
        )


def test_main_comparison_rankings_at_primary_noise():
    rows = load_table()
    noisy, mppca, p2s, mds2s, drcnet, restormer = MAIN_IDS

    def metric(row_id, name):
        return Decimal(rows[row_id][name])

    assert [
        row_id
        for row_id in (
            *MAIN_IDS[1:],
            "drcnet_supervised_s010",
            "restormer_supervised_s010",
        )
        if metric(row_id, "md_mae_mm2_s") < metric(noisy, "md_mae_mm2_s")
    ] == ["drcnet_supervised_s010"]
    assert sorted(MAIN_IDS[1:], key=lambda key: metric(key, "psnr_roi")) == [
        p2s,
        restormer,
        drcnet,
        mds2s,
        mppca,
    ]


def test_protocol_statements():
    tex = TEX.read_text()
    assert "using ordinary least squares" not in tex
    assert "8--12 hours" not in tex
    for statement in (
        "weighted least squares (WLS)",
        r"clean phantom \(b=0\) volumes are prepended",
        "native DWI outputs",
        "excluding \\(b=0\\) volumes",
        "506,452 voxels",
        "exact OLS",
        r"360 epochs on \(32\times32\) patches with stride 8",
        "192 prediction draws per target volume",
        "nearest window that contains it",
        "Stanford HARDI $K$ sweep (per-volume rescaling)",
        "NVIDIA L4 with CUDA 12.1",
        "Tesla T4",
        "clipped to $[0,1]$",
    ):
        assert statement in tex


def test_noise_clipping_is_stated():
    from utils.noise import add_noise

    tex = TEX.read_text()
    assert (
        "clipped to $[0,1]$" in tex
        or "clip the corrupted" in tex.lower()
        or "clipped to [0,1]" in tex
    )
    noisy = add_noise(np.ones((4, 4, 2, 2)), 0.2, noise_type="rician")
    assert float(noisy.max()) <= 1.0


def test_unsupported_statements_are_gone():
    tex = TEX.read_text()
    assert "memory demand" not in tex
    assert "homogeneous tissue" not in tex


def test_required_citations():
    tex = TEX.read_text()
    bib = (TEX.parent / "references.bib").read_text()
    for key in (
        "xiang2023ddm2",
        "fadnavis2024patch2self2",
        "martin2025ssdlft",
        "jones2004rician",
    ):
        assert key in bib
        assert key in tex
        block = bib.split("{" + key, 1)[1].split("@", 1)[0]
        assert "doi" in block.lower() or "url" in block.lower()
