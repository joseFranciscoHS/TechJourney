from pathlib import Path

from paper_eval.dbrain_dti_rows import load_inventory
from paper_eval.tier0b_batch import (
    INVENTORY,
    MANIFEST,
    NOISE_SEED,
    REPLICATE_SEEDS,
    SEED_ROWS,
    SEED_SETS,
    effective_settings,
    load_manifest_jobs,
    passes_per_volume,
    sampling_gain_repeats,
)
from utils.repro_seed import resolve_inference_seed, resolve_noise_seed
from utils.run_paths import train_variant_segment

ROOT = Path(__file__).resolve().parents[1]


def test_seed_jobs_change_only_training_seed():
    inv, jobs = load_inventory(ROOT / INVENTORY), load_manifest_jobs(ROOT / MANIFEST)
    rows = {row["id"]: row for row in inv["rows"]}
    folders = set()
    for row_id in SEED_ROWS:
        base = [str(token) for token in jobs[rows[row_id]["job"]]["command"]]
        for seed in REPLICATE_SEEDS:
            cmd = base + [
                t for item in SEED_SETS for t in ("--set", item.format(seed=seed))
            ]
            settings = effective_settings(cmd, ROOT / "src")
            assert settings.train.seed == seed
            assert (
                resolve_noise_seed(settings)
                == resolve_inference_seed(settings)
                == 91021
            )
            assert passes_per_volume(settings) == 192
            segment = train_variant_segment(
                settings, "dbrain", progressive_applies=True
            )
            assert segment == f"_var_seed{seed}"
            folders.add((row_id, segment))
    assert len(folders) == 8
    assert NOISE_SEED == 91021


def test_sampling_claim_follows_rule():
    import csv

    assert sampling_gain_repeats(
        {"DRCNet": [0.43, 0.40, 0.41], "Restormer": [0.49, 0.48, 0.47]}
    )
    assert not sampling_gain_repeats(
        {"DRCNet": [0.43, -0.01, 0.41], "Restormer": [0.49, 0.48, 0.47]}
    )
    path = ROOT / "experiments" / "tier0b_results" / "seed_replicates.csv"
    if not path.is_file():
        raise AssertionError("seed_replicates.csv is missing")
    gains = {"DRCNet": [], "Restormer": []}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        gains[row["backbone"]].append(float(row["gain"]))
    tex = (ROOT / "paper" / "Sepulveda_dwmri_restormer.tex").read_text()
    if sampling_gain_repeats(gains):
        assert "the RGS advantage repeats in all six seed comparisons" in tex
    else:
        assert "the RGS advantage is not consistent across seeds" in tex


def test_replicates_match_registry():
    import csv

    from paper_eval.tier0b_gates import load_registry
    from paper_eval.tier0b_table import TABLE_NAME

    results = ROOT / "experiments" / "tier0b_results"
    path = results / "seed_replicates.csv"
    if not path.is_file():
        raise AssertionError("seed_replicates.csv is missing")
    table = {
        row["id"]: row
        for row in csv.DictReader((results / TABLE_NAME).open(encoding="utf-8"))
    }
    registry = load_registry(results / "seed_registry.jsonl")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 6
    for row in rows:
        seed = int(row["seed"])
        backbone = row["backbone"]
        rgs_id = (
            "drcnet_rgs_k16_s010" if backbone == "DRCNet" else "restormer_rgs_k16_s010"
        )
        seq_id = "drcnet_seq_k16" if backbone == "DRCNet" else "restormer_seq_k16"
        if seed == 91021:
            rgs = float(table[rgs_id]["psnr_roi"])
            seq = float(table[seq_id]["psnr_roi"])
        else:
            rgs = float(
                registry[f"{rgs_id}_seed{seed}"]["image_metrics"]["variants"]["clip"][
                    "roi"
                ]["psnr"]
            )
            seq = float(
                registry[f"{seq_id}_seed{seed}"]["image_metrics"]["variants"]["clip"][
                    "roi"
                ]["psnr"]
            )
        assert abs(float(row["rgs_psnr_roi"]) - rgs) <= 1e-12
        assert abs(float(row["seq_psnr_roi"]) - seq) <= 1e-12
        assert abs(float(row["gain"]) - (rgs - seq)) <= 1e-12


def test_seed_table_matches_csv():
    import csv
    from decimal import ROUND_HALF_UP, Decimal

    path = ROOT / "experiments" / "tier0b_results" / "seed_replicates.csv"
    tex = (ROOT / "paper" / "Sepulveda_dwmri_restormer.tex").read_text()
    block = tex.split(r"\label{tab:seed_replicates}", 1)[1].split(r"\end{tabular}", 1)[
        0
    ]
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 6
    for row in rows:
        rgs = Decimal(row["rgs_psnr_roi"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        seq = Decimal(row["seq_psnr_roi"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        gain = Decimal(row["gain"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        gain_tex = f"$-{abs(gain)}$" if gain < 0 else f"{gain}"
        line = f"{row['backbone']} & {row['seed']} & {rgs} & {seq} & {gain_tex}"
        assert line in block, line


def _signed(value, digits):
    from decimal import ROUND_HALF_UP, Decimal

    quantized = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    text = f"{abs(quantized):.{digits}f}"
    return f"+{text}" if quantized > 0 else f"-{text}" if quantized < 0 else text


def test_seed_table_matches_reports():
    import json
    from decimal import ROUND_HALF_UP, Decimal

    results = ROOT / "experiments" / "tier0b_results"
    bias = {
        row["id"]: row
        for row in json.loads(
            (results / "intensity_bias.json").read_text(encoding="utf-8")
        )["runs"]
    }
    split = {
        row["id"]: row
        for row in json.loads(
            (results / "ssim_mask_split.json").read_text(encoding="utf-8")
        )["runs"]
    }
    tex = (ROOT / "paper" / "Sepulveda_dwmri_restormer.tex").read_text()
    block = tex.split(r"\label{tab:seed_replicates}", 1)[1].split(r"\end{tabular}", 1)[
        0
    ]
    import csv

    rows = list(
        csv.DictReader((results / "seed_replicates.csv").open(encoding="utf-8"))
    )
    assert len(rows) == 6
    for row in rows:
        backbone, seed = row["backbone"], int(row["seed"])
        prefix = "drcnet" if backbone == "DRCNet" else "restormer"
        rgs_id = (
            f"{prefix}_rgs_k16_s010"
            if seed == 91021
            else f"{prefix}_rgs_k16_s010_seed{seed}"
        )
        seq_id = (
            f"{prefix}_seq_k16" if seed == 91021 else f"{prefix}_seq_k16_seed{seed}"
        )
        rgs = Decimal(row["rgs_psnr_roi"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        seq = Decimal(row["seq_psnr_roi"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        gain = Decimal(row["gain"]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        gain_tex = f"$-{abs(gain)}$" if gain < 0 else f"{gain}"
        crop = split[rgs_id]["ssim_roi"] - split[seq_id]["ssim_roi"]
        mask = split[rgs_id]["ssim_in_mask"] - split[seq_id]["ssim_in_mask"]
        line = (
            f"{backbone} & {seed} & {rgs} & {seq} & {gain_tex} & "
            f"${_signed(bias[rgs_id]['bias'], 4)}$ & ${_signed(bias[seq_id]['bias'], 4)}$ & "
            f"${_signed(crop, 4)}$ & ${_signed(mask, 4)}$"
        )
        assert line in block, line
