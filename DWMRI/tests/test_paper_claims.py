import csv
import json
import re
from decimal import Decimal

import numpy as np
import pytest

from paper_eval.paper_claims import (
    _resolve,
    _resolve_run,
    load_run_report,
    load_seed_runs,
    render_claims,
    run_pairs,
)
from paper_eval.paper_tables import (
    MAIN_IDS,
    SIGMA_METHODS,
    SIGMAS,
    TEX,
    load_table,
    with_in_mask,
)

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


def _synth_report():
    """Six pairs. Only the last has higher RGS MSE, and 93.7% of that gap is bias."""
    rows = {}
    specs = (
        ("DRCNet", 1, "0.10", "0.12", "0.02", "0.02", "0.50", "0.49", "0.90", "0.89"),
        ("DRCNet", 2, "0.11", "0.13", "0.02", "0.02", "0.51", "0.50", "0.91", "0.90"),
        ("DRCNet", 3, "0.12", "0.14", "0.02", "0.02", "0.52", "0.51", "0.92", "0.91"),
        (
            "Restormer",
            1,
            "0.10",
            "0.12",
            "0.03",
            "0.02",
            "0.53",
            "0.52",
            "0.93",
            "0.92",
        ),
        (
            "Restormer",
            2,
            "0.11",
            "0.13",
            "0.03",
            "0.02",
            "0.54",
            "0.53",
            "0.94",
            "0.93",
        ),
        # bias**2 gap 0.00937 over MSE gap 0.01 → 93.7%, floored to 93
        (
            "Restormer",
            3,
            "0.21",
            "0.20",
            "0.098843",
            "0.02",
            "0.55",
            "0.54",
            "0.80",
            "0.81",
        ),
    )
    for name, seed, r_mse, s_mse, r_bias, s_bias, r_ssim, s_ssim, r_in, s_in in specs:
        for sampling, mse, bias, ssim, inside in (
            ("rgs", r_mse, r_bias, r_ssim, r_in),
            ("sequential", s_mse, s_bias, s_ssim, s_in),
        ):
            row_id = f"{name}_{sampling}_{seed}"
            rows[row_id] = {
                "id": row_id,
                "backbone": name,
                "sampling": sampling,
                "seed": seed,
                "mse_roi": Decimal(mse),
                "bias": Decimal(bias),
                "excess_bias": Decimal(bias) - Decimal("0.02"),
                "bias_share": Decimal(bias) ** 2 / Decimal(mse),
                "ssim_roi": Decimal(ssim),
                "ssim_in_mask": Decimal(inside),
                "error_variance": Decimal(mse) - Decimal(bias) ** 2,
            }
    rows["noisy_s010"] = {
        "id": "noisy_s010",
        "bias": Decimal("0.0233"),
        "bias_share": Decimal("0.054"),
        "mse_roi": Decimal("0.01"),
        "excess_bias": Decimal("0"),
        "error_variance": Decimal("0.009"),
    }
    return {"rows": rows, "outside_pct": Decimal("61.12")}


def test_run_operations():
    report = _synth_report()
    assert _resolve_run(["run_value", "bias", "noisy_s010"], report) == "+0.0233"
    assert (
        _resolve_run(["run_value", "excess_bias", "DRCNet_rgs_1"], report) == "0.0000"
    )
    assert _resolve_run(["pair_wins", "ssim_roi"], report) == "six"
    assert _resolve_run(["pair_wins", "ssim_in_mask"], report) == "five"
    assert _resolve_run(["pair_wins", "mse_roi"], report) == "five"
    assert _resolve_run(["pair_wins", "error_variance"], report) == "five"
    assert _resolve_run(["lost_pairs", "mse_roi"], report) == "one"
    assert _resolve_run(["lost_bias_pct", "mse_roi"], report) == "93"
    assert _resolve_run(["outside_mask_pct", "ssim_roi"], report) == "61"
    assert _resolve_run(["pair_gain_min", "ssim_roi"], report) == "0.0100"
    assert _resolve_run(["pair_gain_max", "ssim_roi"], report) == "0.0100"


def _write_run_reports(tmp_path, *, drop=False, roi=506452, ssim_delta=Decimal("0")):
    bias = json.loads(
        (
            TEX.parents[1] / "experiments" / "tier0b_results" / "intensity_bias.json"
        ).read_text(encoding="utf-8")
    )
    ssim = json.loads(
        (
            TEX.parents[1] / "experiments" / "tier0b_results" / "ssim_mask_split.json"
        ).read_text(encoding="utf-8")
    )
    if drop:
        ssim["runs"] = ssim["runs"][1:]
    ssim["roi_voxels"] = roi
    if ssim_delta:
        ssim["runs"][0]["ssim_roi"] = float(
            Decimal(str(ssim["runs"][0]["ssim_roi"])) + ssim_delta
        )
    bias_path = tmp_path / "intensity_bias.json"
    ssim_path = tmp_path / "ssim_mask_split.json"
    bias_path.write_text(json.dumps(bias), encoding="utf-8")
    ssim_path.write_text(json.dumps(ssim), encoding="utf-8")
    return bias_path, ssim_path


def test_run_report_rejects_bad_input(tmp_path):
    table = load_table()
    bias, ssim = _write_run_reports(tmp_path, drop=True)
    with pytest.raises(ValueError, match="run_ids_mismatch"):
        load_run_report(table, bias, ssim)
    bias, ssim = _write_run_reports(tmp_path, roi=1)
    with pytest.raises(ValueError, match="run_protocol_mismatch|run_roi_mismatch"):
        load_run_report(table, bias, ssim)
    bias, ssim = _write_run_reports(tmp_path, ssim_delta=Decimal("0.01"))
    with pytest.raises(ValueError, match="run_ssim_mismatch"):
        load_run_report(table, bias, ssim)


def test_run_facts():
    table = load_table()
    report = load_run_report(table)
    rest = [
        row_id
        for row_id, row in report["rows"].items()
        if row.get("backbone") == "Restormer"
    ]
    drc_rep = [
        row_id
        for row_id, row in report["rows"].items()
        if row.get("backbone") == "DRCNet" and int(row["seed"]) != 91021
    ]
    rgs = [
        row_id for row_id, row in report["rows"].items() if row.get("sampling") == "rgs"
    ]
    assert _resolve_run(["run_min", "bias_share"], report) == "15"
    assert _resolve_run(["run_max", "bias_share"], report) == "68"
    assert _resolve_run(["run_min", "excess_bias", *drc_rep], report) == "0.0082"
    assert _resolve_run(["run_max", "excess_bias", *drc_rep], report) == "0.0170"
    assert _resolve_run(["run_above_floor", "excess_bias", *rest], report) == "five"
    assert _resolve_run(["lost_pairs", "mse_roi"], report) == "three"
    assert _resolve_run(["lost_bias_pct", "mse_roi"], report) == "93"
    assert _resolve_run(["outside_mask_pct", "ssim_roi"], report) == "61"
    assert _resolve_run(["pair_wins", "ssim_roi"], report) == "six"
    assert _resolve_run(["pair_wins", "ssim_in_mask"], report) == "five"
    assert _resolve_run(["run_min", "bias", *rgs], report) == "+0.0233"
    assert _resolve_run(["run_max", "bias", *rgs], report) == "+0.0653"


def test_run_gap():
    table = load_table()
    report = load_run_report(table)
    rest_rgs = [
        row_id
        for row_id, row in report["rows"].items()
        if row.get("backbone") == "Restormer" and row.get("sampling") == "rgs"
    ]
    assert (
        _resolve_run(
            ["run_gap", "ssim_in_mask", "restormer_2d_k16", "restormer_rgs_k16_s010"],
            report,
        )
        == "0.0002"
    )
    assert (
        _resolve_run(
            [
                "run_gap",
                "ssim_in_mask",
                "restormer3d_large_k16",
                "restormer_rgs_k16_s010",
            ],
            report,
        )
        == "0.0048"
    )
    assert _resolve_run(["run_gap", "ssim_in_mask", *rest_rgs], report) == "0.0080"
    with pytest.raises(ValueError, match="run_gap_needs_two_rows"):
        _resolve_run(["run_gap", "ssim_in_mask", "restormer_2d_k16"], report)
    assert len([row for row in report["rows"].values() if "sampling" in row]) == 12
    assert len(run_pairs(report["rows"])) == 6
    assert with_in_mask(table)["restormer_2d_k16"]["ssim_in_mask"]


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


def test_ssim_wins_state_both_scopes():
    hits = [
        p
        for p in TEX.read_text().split("\n\n")
        if "SSIM-ROI" in p and "of six pairs, by" in p
    ]
    assert len(hits) == 1
    for phrase in ("exploratory", "inside the evaluation mask", "five of six pairs"):
        assert phrase in hits[0]


def test_ssim_text_follows_the_rule():
    """Rule fixed before measuring: no in-mask win, no SSIM-ROI claim up front."""
    rows = with_in_mask(load_table())
    slice_wise, volumetric = (
        Decimal(rows[key]["ssim_in_mask"])
        for key in ("restormer_2d_k16", "restormer_rgs_k16_s010")
    )
    assert slice_wise <= volumetric
    tex = TEX.read_text()
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    closing = tex.split(r"\section{Discussion}", 1)[1]
    assert "SSIM-ROI" not in abstract
    assert "SSIM-ROI" not in closing
    assert "ROI image fidelity" not in closing


def test_architecture_ssim_states_both_scopes():
    body = _section_body(
        TEX.read_text(),
        r"\subsection{Backbone Capacity and Spatial Dimensionality}",
    )
    assert "best image-domain scores" not in body
    hits = [p for p in body.split("\n\n") if "0.4914 versus 0.4904" in p]
    assert len(hits) == 1
    for phrase in ("0.9237 versus 0.9239", "inside the evaluation mask", "background"):
        assert phrase in hits[0]


def test_bias_text_separates_floor_and_excess():
    tex = TEX.read_text()
    methods = tex.split(r"\section{Experimental Results}", 1)[0]
    assert "Rician floor" in methods
    assert "excess" in methods.lower()
    assert "does not explicitly correct Rician magnitude bias" not in tex
    assert "intensity bias" in tex.split(r"\section{Discussion}", 1)[1]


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
    for token in ("91041", "1.47", "3.62", "0.0653", "0.0233", "0.9237", "0.9287"):
        assert token in text, token
