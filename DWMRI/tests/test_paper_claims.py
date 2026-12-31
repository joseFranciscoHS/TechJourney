import csv
import json
import re
from decimal import Decimal

import numpy as np
import pytest

from paper_eval.paper_claims import _resolve, load_seed_runs, render_claims
from paper_eval.paper_tables import MAIN_IDS, SIGMA_METHODS, SIGMAS, TEX, load_table

CROP_VOXELS = 128 * 128 * 96
# TODO: tech debt — lexical guard; paraphrased claims need a manual read
WIN = re.compile(r"\b(above|exceed\w*|outperform\w*|higher|improv\w*|better)\b", re.I)
SINGLE_SEED_FLOATS = (
    "tab:main_comparison",
    "tab:objective_controlled_ablation",
    "tab:sampling_ablations",
    "tab:3d_vs_2d",
    "tab:sigma_sweep",
    "tab:film_ablation",
    "fig:k_sweep",
    "fig:accuracy_cost_pareto",
    "fig:sigma_robustness",
)
GENERAL_CLAIMS = (
    "above Patch2Self (",
    "both Hybrid RGS backbones outperform Patch2Self",
    "the DRCNet instance exceeds Patch2Self and approaches MD-S2S",
    "because it minimizes FA-MAE for both backbones",
    "the optimal subset size remains backbone dependent",
    "Subset size still matters and the best choice depends",
    "Restormer reaches its best PSNR-ROI at",
)
SINGLE_SEED_SECTIONS = (
    r"\subsection{Backbone Capacity and Spatial Dimensionality}",
    r"\subsection{Robustness to Noise Level}",
    r"\subsection{Gradient Direction Conditioning via FiLM}",
)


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


def _synth_seeds():
    return {
        "DRCNet": {
            "psnr_roi": [Decimal("3"), Decimal("1"), Decimal("2")],
            "fa_mae": [Decimal("0.03"), Decimal("0.05"), Decimal("0.04")],
        },
        "Restormer": {
            "psnr_roi": [Decimal("3"), Decimal("1"), Decimal("2")],
            "fa_mae": [Decimal("0.03"), Decimal("0.05"), Decimal("0.04")],
        },
    }


def test_seed_operations():
    table = {
        "p2s_s010": {"psnr_roi": "2.5", "fa_mae": "0.045"},
        "drcnet_rgs_k5": {"psnr_roi": "1"},
        "drcnet_rgs_k10": {"psnr_roi": "2"},
        "drcnet_rgs_k16_s010": {"psnr_roi": "4"},
        "drcnet_rgs_k24": {"psnr_roi": "3"},
        "drcnet_rgs_k30": {"psnr_roi": "0"},
    }
    seeds = _synth_seeds()
    assert (
        _resolve(["seed_min", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "1.00"
    )
    assert (
        _resolve(["seed_max", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "3.00"
    )
    assert (
        _resolve(["seed_spread", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "2.00"
    )
    # PSNR-ROI: higher is better. FA-MAE: lower is better.
    assert (
        _resolve(
            ["seed_wins", "psnr_roi", "DRCNet", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "one"
    )
    assert (
        _resolve(
            ["seed_wins", "fa_mae", "DRCNet", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "two"
    )
    assert (
        _resolve(["sweep_spread", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "4.00"
    )


def _write_seed_fixture(tmp_path, table, *, drop_seed=None, bad_roi=False):
    seeds_csv = tmp_path / "seed_replicates.csv"
    registry = tmp_path / "seed_registry.jsonl"
    rows = []
    lines = []
    for name in ("DRCNet", "Restormer"):
        row_id = f"{name.lower()}_rgs_k16_s010"
        ref = table[row_id]
        for seed, psnr in (
            ("91021", ref["psnr_roi"]),
            ("91031", "25.00"),
            ("91041", "24.00"),
        ):
            if drop_seed == seed and name == "DRCNet":
                continue
            rows.append(
                {
                    "backbone": name,
                    "seed": seed,
                    "rgs_psnr_roi": psnr,
                    "seq_psnr_roi": "0",
                    "gain": "0",
                    "gpu_name": "x",
                    "source": "x",
                }
            )
            if seed == "91021":
                continue
            roi = (
                1
                if bad_roi and name == "DRCNet" and seed == "91031"
                else int(ref["roi_voxels"])
            )
            lines.append(
                json.dumps(
                    {
                        "job_id": f"{row_id}_seed{seed}",
                        "status": "success",
                        "train_config": {"noise_seed": int(ref["noise_seed"])},
                        "dti_metrics": {
                            "fa_mae": 0.04,
                            "dti_protocol_version": int(ref["dti_protocol_version"]),
                            "dti_roi_voxels": roi,
                        },
                    }
                )
            )
    with seeds_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return seeds_csv, registry


def test_seed_runs_reject_bad_input(tmp_path):
    table = load_table()
    seeds_csv, registry = _write_seed_fixture(tmp_path, table, drop_seed="91041")
    with pytest.raises(ValueError, match="replicates_need_three_seeds"):
        load_seed_runs(table, seeds_csv, registry)
    seeds_csv, registry = _write_seed_fixture(tmp_path, table, bad_roi=True)
    with pytest.raises(ValueError, match="seed_run_invalid"):
        load_seed_runs(table, seeds_csv, registry)


def test_seed_rankings():
    table = load_table()
    seeds = load_seed_runs(table)
    p2s = Decimal(table["p2s_s010"]["psnr_roi"])
    mds = Decimal(table["mds2s_s010"]["psnr_roi"])
    p2s_fa = Decimal(table["p2s_s010"]["fa_mae"])
    assert (
        _resolve(
            ["seed_wins", "psnr_roi", "DRCNet", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "one"
    )
    assert (
        _resolve(
            ["seed_wins", "psnr_roi", "Restormer", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "two"
    )
    assert (
        _resolve(
            ["seed_wins", "psnr_roi", "DRCNet", "mds2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "zero"
    )
    assert (
        _resolve(
            ["seed_wins", "psnr_roi", "Restormer", "mds2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "zero"
    )
    assert (
        _resolve(
            ["seed_wins", "fa_mae", "DRCNet", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "three"
    )
    assert (
        _resolve(
            ["seed_wins", "fa_mae", "Restormer", "p2s_s010"],
            table,
            [],
            CROP_VOXELS,
            seeds,
        )
        == "three"
    )
    rest_margins = [run - p2s for run in seeds["Restormer"]["psnr_roi"] if run > p2s]
    assert min(rest_margins).quantize(Decimal("0.01")) == Decimal("0.03")
    assert all(run < mds for run in seeds["DRCNet"]["psnr_roi"])
    assert all(run < mds for run in seeds["Restormer"]["psnr_roi"])
    assert all(run < p2s_fa for run in seeds["DRCNet"]["fa_mae"])
    assert all(run < p2s_fa for run in seeds["Restormer"]["fa_mae"])


def test_seed_facts():
    table = load_table()
    seeds = load_seed_runs(table)
    assert (
        _resolve(["seed_spread", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "1.47"
    )
    assert (
        _resolve(
            ["seed_spread", "psnr_roi", "Restormer"], table, [], CROP_VOXELS, seeds
        )
        == "3.62"
    )
    assert (
        _resolve(["sweep_spread", "psnr_roi", "DRCNet"], table, [], CROP_VOXELS, seeds)
        == "1.57"
    )
    assert (
        _resolve(
            ["sweep_spread", "psnr_roi", "Restormer"], table, [], CROP_VOXELS, seeds
        )
        == "0.67"
    )


def sentences(tex):
    return re.split(r"(?<=\.)\s+(?=[A-Z\\])", re.sub(r"\s+", " ", tex))


def test_patch2self_wins_name_the_seeds():
    bare = [
        s
        for s in sentences(TEX.read_text())
        if "Patch2Self" in s and "PSNR-ROI" in s and WIN.search(s) and "seed" not in s
    ]
    assert bare == []


def test_general_claims_are_gone():
    tex = TEX.read_text()
    assert [claim for claim in GENERAL_CLAIMS if claim in tex] == []


@pytest.mark.parametrize("label", SINGLE_SEED_FLOATS)
def test_single_seed_captions(label):
    head = TEX.read_text().split(rf"\label{{{label}}}")[0]
    assert "training seed" in head[head.rindex(r"\caption{") :]


def _section_body(tex, heading):
    start = tex.index(heading) + len(heading)
    nxt = re.search(r"\\(?:sub)*section\{", tex[start:])
    return tex[start : start + nxt.start()] if nxt else tex[start:]


@pytest.mark.parametrize("heading", SINGLE_SEED_SECTIONS)
def test_single_seed_sections_say_so(heading):
    body = _section_body(TEX.read_text(), heading)
    assert "training seed" in body


def test_pdf_is_current():
    import shutil
    import subprocess

    gs = shutil.which("gs")
    if not gs:
        pytest.skip("gs is not available")
    pdf = TEX.with_suffix(".pdf")
    text = subprocess.check_output(
        [gs, "-q", "-sDEVICE=txtwrite", "-o", "-", str(pdf)],
        stderr=subprocess.DEVNULL,
    ).decode("utf-8", "replace")
    for token in ("91041", "1.47", "3.62"):
        assert token in text, token
