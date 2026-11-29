"""Per-row D-Brain DTI recompute, inventory coverage and stale-metric guards (Tier 0b)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from paper_eval.dbrain_dti_rows import (
    DTI_TABLES,
    build_rows,
    load_inventory,
    load_reference,
    read_run_metrics_row,
    recompute_array_row,
    write_outputs,
)
from paper_eval.dti_metrics import canonical_dti_fields, evaluate_dti_canonical
from paper_eval.summarize_registry import _flatten
from utils.data import invert_normalization
from utils.noise import add_noise

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "experiments" / "dbrain_dti_rows.yaml"
TEX = ROOT / "paper" / "Sepulveda_dwmri_restormer.tex"
SEED_A, SEED_B = 91021, 91022
NB0, G, B = 6, 30, 2500.0
PROLATE = np.diag([1.6e-3, 0.4e-3, 0.4e-3])


def _load_script(name):
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_exp_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- Step 1: collectors drop legacy DTI ---------------------------------------


def test_canonical_dti_fields_passes_v2_only():
    v2 = canonical_dti_fields(
        {"fa_mae": 0.03, "md_mae": 6e-5, "dti_protocol_version": 2}
    )
    assert v2["fa_mae"] == 0.03 and v2["md_mae"] == 6e-5
    for legacy in (
        {"fa_mae": 0.2575},
        {"fa_mae": 0.2575, "dti_protocol_version": 1},
        None,
    ):
        out = canonical_dti_fields(legacy)
        assert out["fa_mae"] is None and out["md_mae"] is None


def test_collectors_drop_legacy_dti(tmp_path):
    collect = _load_script("collect_paper_artifacts")
    for name, dti in (
        ("legacy", {"fa_mae": 0.2575, "md_mae": 3450.7}),
        ("canonical", {"fa_mae": 0.0348, "md_mae": 7.6e-5, "dti_protocol_version": 2}),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.json").write_text(json.dumps({"psnr": 23.9}), encoding="utf-8")
        (run / "dti_metrics.json").write_text(json.dumps(dti), encoding="utf-8")
    rows = {
        r["metrics_relpath"].split("/")[0]: r for r in collect._metric_rows(tmp_path)
    }
    assert rows["legacy"]["fa_mae"] is None and rows["legacy"]["md_mae"] is None
    assert rows["canonical"]["fa_mae"] == pytest.approx(0.0348)

    flat = _flatten([{"dti_metrics": {"fa_mae": 0.2575, "md_mae": 3450.7}}])
    assert flat[0]["fa_mae"] is None and flat[0]["md_mae"] is None


# --- Step 2: explicit noise seed in exports ----------------------------------


def test_export_pair_seed_independent_of_global_rng(tmp_path, monkeypatch):
    nii = tmp_path / "synth.nii"
    data = np.random.default_rng(0).uniform(10, 500, (8, 8, 9, 10)).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(nii))
    export = _load_script("paper_export_dbrain_volume_pair")
    noisy = []
    for prior_seed in (1, 2):
        out = tmp_path / f"out_{prior_seed}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "paper_export_dbrain_volume_pair.py",
                "--config",
                str(ROOT / "src" / "drcnet_hybrid_rgs" / "config.yaml"),
                "--out-dir",
                str(out),
                "--nii-path",
                str(nii),
                "--bvecs-path",
                str(tmp_path / "unused_bmatrix.txt"),
            ],
        )
        np.random.seed(prior_seed)
        export.main()
        noisy.append(np.load(out / "noisy_dwi_xyzv.npy"))
        meta = json.loads((out / "export_meta.json").read_text(encoding="utf-8"))
        assert meta["noise_seed"] == SEED_A
    np.testing.assert_array_equal(noisy[0], noisy[1])


def test_qualitative_export_script_uses_paper_noise_seed():
    text = (ROOT / "experiments" / "export_dbrain_qualitative_volumes.sh").read_text(
        encoding="utf-8"
    )
    assert f"dbrain.train.seed={SEED_A}" in text
    assert f"dbrain.train.seed={SEED_B}" not in text


# --- Step 4: inventory --------------------------------------------------------


def _tex_table_keys(tex, label):
    start = tex.index(f"\\label{{tab:{label}}}")
    body = tex[start : tex.index("\\end{table}", start)]
    body = body[body.index("\\midrule") : body.rindex("\\bottomrule")]
    keys = set()
    for line in body.splitlines():
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\"):
            continue
        if line.startswith("\\multicolumn") or "\\Delta" in line:
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        keys.add(tuple(cells[:2]))
    return keys


def test_inventory_is_valid():
    inv = load_inventory(INVENTORY)
    ids = [r["id"] for r in inv["rows"]]
    assert len(ids) == len(set(ids)) == 35
    assert inv["reference"]["roi_voxels"] == 506_452
    assert inv["reference"]["noise_seed"] == SEED_A


def test_inventory_covers_manuscript_dti_tables():
    inv = load_inventory(INVENTORY)
    tex = TEX.read_text(encoding="utf-8")
    for label in DTI_TABLES:
        n_tex = len(_tex_table_keys(tex, label))
        # Each sigma_sweep line carries FA for MP-PCA, DRCNet and Restormer.
        expected = 3 * n_tex if label == "sigma_sweep" else n_tex
        n_rows = sum(label in r["tables"] for r in inv["rows"])
        assert n_tex > 0 and n_rows >= expected, (label, n_rows, expected)


def test_inventory_rejects_ready_row_without_source(tmp_path):
    bad = tmp_path / "inv.yaml"
    bad.write_text(
        INVENTORY.read_text(encoding="utf-8").replace(
            "status: pending_lightning\n    job: mds2s_dbrain_final",
            "status: ready\n    job: mds2s_dbrain_final",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mds2s_s010"):
        load_inventory(bad)


# --- Step 4: array and run_metrics rows ---------------------------------------


def _encode(bvals, g):
    gx, gy, gz = np.asarray(g).T
    return np.asarray(bvals)[:, None] * np.stack(
        [gx * gx, 2 * gx * gy, 2 * gx * gz, gy * gy, 2 * gy * gz, gz * gz], axis=1
    )


@pytest.fixture
def synth(tmp_path):
    """6x6x7 FOV phantom (crop Z=6) with a 2x2x2 prolate tissue block, like D-Brain."""
    v = np.random.default_rng(91021).normal(size=(G, 3))
    g = v / np.linalg.norm(v, axis=1, keepdims=True)
    np.savetxt(
        tmp_path / "bm.txt", np.vstack([np.zeros((NB0, 6)), _encode(np.full(G, B), g)])
    )
    g_full = np.vstack([np.zeros((NB0, 3)), g])
    bvals = np.r_[np.zeros(NB0), np.full(G, B)]
    signal = 1000.0 * np.exp(-bvals * np.einsum("ni,ij,nj->n", g_full, PROLATE, g_full))
    vol = np.full((6, 6, 7, NB0 + G), 5.0)
    vol[2:4, 2:4, 2:4, :] = signal
    nib.save(
        nib.Nifti1Image(vol.astype(np.float32), np.eye(4)), str(tmp_path / "synth.nii")
    )
    ref_cfg = {
        "nii": "synth.nii",
        "bmatrix": "bm.txt",
        "bvalue": B,
        "crop": [6, 6, 6],
        "nb0": NB0,
        "n_dwi": G,
        "roi_threshold": 0.02,
        "roi_voxels": 8,
        "noise_type": "rician",
        "noise_seed": SEED_A,
        "noise_alt_seed": SEED_B,
        "noise_check_z": None,
    }
    return tmp_path, ref_cfg, load_reference(ref_cfg, tmp_path)


def _write_export(root, ref, seed, *, noisy_b0=False, name="arm"):
    np.random.seed(seed)
    noisy01 = add_noise(ref.gt_fov01, 0.1, noise_type="rician")[:6, :6, :6]
    dwi01 = noisy01[..., NB0:].astype(np.float64)
    b0 = (
        invert_normalization(noisy01[..., :NB0], ref.norm_params[:NB0])
        if noisy_b0
        else ref.gt_phys_b0
    )
    phys = np.concatenate([b0, invert_normalization(dwi01, ref.norm_params[NB0:])], -1)
    np.save(root / f"{name}.npy", phys.astype(np.float32))
    row = {
        "id": name,
        "label": name,
        "tables": ["main_comparison"],
        "sigma": 0.1,
        "status": "ready",
        "job": "synthetic",
        "source": {"kind": "array", "path": f"{name}.npy"},
    }
    return row, dwi01


def test_array_row_matches_direct_canonical(synth):
    root, ref_cfg, ref = synth
    row, dwi01 = _write_export(root, ref, SEED_A)
    out = recompute_array_row(row, ref, ref_cfg, root)
    direct = evaluate_dti_canonical(
        dwi01, ref.gt_full01, ref.norm_params, ref.bvals, ref.bvecs, nb0=NB0
    )
    assert out["dti_roi_voxels"] == 8
    assert out["fa_mae"] == pytest.approx(direct["fa_mae"], abs=1e-6)
    assert out["md_mae"] == pytest.approx(direct["md_mae"], rel=1e-5)
    assert out["noise_realization_ok"] is True

    rows = build_rows({"reference": ref_cfg, "rows": [row]}, root)
    paths = write_outputs(rows, root / "out")
    with open(paths["csv"], newline="", encoding="utf-8") as fh:
        written = list(csv.DictReader(fh))
    assert float(written[0]["fa_mae"]) == pytest.approx(direct["fa_mae"], abs=1e-6)
    assert float(written[0]["md_mae_mm2_s"]) == pytest.approx(
        direct["md_mae"], rel=1e-5
    )


def test_array_row_rejects_noisy_b0(synth):
    root, ref_cfg, ref = synth
    row, _ = _write_export(root, ref, SEED_A, noisy_b0=True)
    with pytest.raises(ValueError, match="export_b0_not_clean_gt"):
        recompute_array_row(row, ref, ref_cfg, root)


def test_array_row_rejects_shape_mismatch(synth):
    root, ref_cfg, ref = synth
    row, _ = _write_export(root, ref, SEED_A)
    np.save(root / "arm.npy", np.load(root / "arm.npy")[:, :, :5])
    with pytest.raises(ValueError, match="export_shape_mismatch"):
        recompute_array_row(row, ref, ref_cfg, root)


def test_array_row_rejects_other_noise_realization(synth):
    root, ref_cfg, ref = synth
    row, _ = _write_export(root, ref, SEED_B)
    with pytest.raises(ValueError, match="noise_realization_mismatch"):
        recompute_array_row(row, ref, ref_cfg, root)


def _metrics_row(root, dti, manifest=None):
    run = root / "run"
    run.mkdir(exist_ok=True)
    (run / "dti_metrics.json").write_text(json.dumps(dti), encoding="utf-8")
    if manifest is not None:
        (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "id": "mppca",
        "source": {"kind": "run_metrics", "path": "run/dti_metrics.json"},
    }


CANONICAL = {
    "fa_mae": 0.0252,
    "md_mae": 5.7e-5,
    "dti_protocol_version": 2,
    "dti_roi": "omega_roi_eval",
    "dti_roi_voxels": 506_452,
}
REF_CFG = {"roi_voxels": 506_452, "noise_seed": SEED_A}


def test_run_metrics_row_accepts_canonical(tmp_path):
    row = _metrics_row(tmp_path, CANONICAL, manifest={"seed": None})
    assert read_run_metrics_row(row, REF_CFG, tmp_path)["fa_mae"] == 0.0252


@pytest.mark.parametrize(
    ("dti", "manifest", "match"),
    [
        ({"fa_mae": 0.0898, "md_mae": 4650.0}, None, "run_metrics_not_canonical"),
        ({**CANONICAL, "dti_roi_voxels": 506_453}, None, "run_metrics_roi_mismatch"),
        (CANONICAL, {"seed": SEED_B}, "run_metrics_seed_mismatch"),
    ],
)
def test_run_metrics_row_rejects_invalid(tmp_path, dti, manifest, match):
    row = _metrics_row(tmp_path, dti, manifest)
    with pytest.raises(ValueError, match=match):
        read_run_metrics_row(row, REF_CFG, tmp_path)


def test_build_rows_passes_pending_rows_without_metrics(tmp_path):
    inv = load_inventory(INVENTORY)
    pending = [r for r in inv["rows"] if r["status"] != "ready"]
    rows = build_rows({"reference": inv["reference"], "rows": pending}, tmp_path)
    assert len(rows) == len(pending)
    assert all(r["fa_mae"] is None and r["job"] for r in rows)
