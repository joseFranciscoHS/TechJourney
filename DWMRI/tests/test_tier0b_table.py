"""Protocol-v2 table consolidation: clip primary, seed, ROI, and inventory ids."""

import csv
import json
from pathlib import Path

import pytest

from paper_eval.dti_metrics import DTI_PROTOCOL_VERSION
from paper_eval.tier0b_batch import NOISE_SEED
from paper_eval.tier0b_gates import ROI_VOXELS
from paper_eval.tier0b_table import (
    POST_CHECK_IDS,
    build_table,
    last_success,
    load_neural_row,
    row_from_run,
    write_table,
)
from utils.eval_protocol import IMAGE_PROTOCOL_VERSION

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "tier0b_results"
TABLE = RESULTS / "dbrain_v2_table.csv"


def _image(*, clip=26.0, rescale=10.0, protocol=IMAGE_PROTOCOL_VERSION, roi=ROI_VOXELS):
    def block(psnr):
        return {
            "full": {"psnr": psnr, "ssim": 0.4},
            "roi": {"psnr": psnr, "ssim": 0.5},
        }

    return {
        "image_protocol_version": protocol,
        "roi_voxels": roi,
        "variants": {"clip": block(clip), "rescale_per_volume": block(rescale)},
    }


def _dti(*, protocol=DTI_PROTOCOL_VERSION, roi=ROI_VOXELS, fa=0.03, md=7.5e-5):
    return {
        "dti_protocol_version": protocol,
        "dti_roi_voxels": roi,
        "fa_mae": fa,
        "md_mae": md,
        "ad_mae": 1.1e-4,
        "rd_mae": 7.0e-5,
    }


def test_row_uses_clip_not_rescale():
    row = row_from_run(
        "x", 0.1, _image(clip=26.0, rescale=10.0), _dti(), noise_seed=NOISE_SEED
    )
    assert row["psnr_roi"] == 26.0
    assert row["psnr"] == 26.0


def test_protocol_v1_raises():
    with pytest.raises(ValueError, match="image protocol"):
        row_from_run("x", 0.1, _image(protocol=1), _dti(), noise_seed=NOISE_SEED)
    with pytest.raises(ValueError, match="dti protocol"):
        row_from_run("x", 0.1, _image(), _dti(protocol=1), noise_seed=NOISE_SEED)


def test_roi_mismatch_raises():
    with pytest.raises(ValueError, match="roi"):
        row_from_run("x", 0.1, _image(roi=1), _dti(), noise_seed=NOISE_SEED)


def test_wrong_noise_seed_raises():
    with pytest.raises(ValueError, match="noise seed"):
        row_from_run("x", 0.1, _image(), _dti(), noise_seed=91022)


def _registry_line(job_id, status, **over):
    entry = {
        "job_id": job_id,
        "status": status,
        "train_config": {"noise_seed": NOISE_SEED},
        "image_metrics": _image(),
        "dti_metrics": _dti(),
    }
    entry.update(over)
    return json.dumps(entry)


def test_last_success_line_wins(tmp_path):
    path = tmp_path / "registry.jsonl"
    path.write_text(
        _registry_line("drcnet_rgs_k16_s010", "failed")
        + "\n"
        + _registry_line("drcnet_rgs_k16_s010", "success")
        + "\n",
        encoding="utf-8",
    )
    loaded = last_success(path)
    assert loaded["drcnet_rgs_k16_s010"]["status"] == "success"

    path.write_text(
        _registry_line("drcnet_rgs_k16_s010", "success")
        + "\n"
        + _registry_line("drcnet_rgs_k16_s010", "failed")
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="last registry status failed"):
        last_success(path)


def test_angular_row_is_kept():
    entry = {
        "job_id": "drcnet_angular_only_k16",
        "status": "success",
        "train_config": {"noise_seed": NOISE_SEED},
        "image_metrics": _image(clip=18.26),
        "dti_metrics": _dti(fa=0.1895, md=8.835e-5),
    }
    inv = {
        "rows": [
            {
                "id": "drcnet_angular_only_k16",
                "label": "DRCNet Angular-Only",
                "sigma": 0.10,
            }
        ]
    }
    row = load_neural_row(entry, inv)
    assert row["id"] == "drcnet_angular_only_k16"
    assert row["psnr_roi"] == pytest.approx(18.26)
    assert row["noise_seed"] == NOISE_SEED


def _write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mini_inventory(path: Path, ids):
    lines = [
        "reference:",
        "  nii: x",
        "  bmatrix: x",
        "  bvalue: 2500",
        "  crop: [8, 8, 8]",
        "  nb0: 1",
        "  n_dwi: 2",
        "  roi_voxels: 506452",
        "rows:",
    ]
    for row_id, sigma in ids:
        lines += [
            f"  - id: {row_id}",
            f"    label: {row_id}",
            "    tables: [main_comparison]",
            f"    sigma: {sigma}",
            "    status: pending_lightning",
            "    job: job",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_missing_or_extra_row_raises(tmp_path):
    inv = tmp_path / "inv.yaml"
    _mini_inventory(inv, [("drcnet_rgs_k16_s010", 0.10)])
    results = tmp_path / "results"
    results.mkdir()
    (results / "infer_registry.jsonl").write_text(
        _registry_line("drcnet_rgs_k16_s010", "success") + "\n", encoding="utf-8"
    )
    (results / "retrain_registry.jsonl").write_text("", encoding="utf-8")
    image_csv = tmp_path / "image.csv"
    dti_csv = tmp_path / "dti.csv"
    _write_csv(image_csv, ["id"], [])
    _write_csv(dti_csv, ["id"], [])
    with pytest.raises(ValueError, match="missing"):
        build_table(
            results=results,
            root=tmp_path,
            inventory=inv,
            image_csv=image_csv,
            dti_csv=dti_csv,
        )

    (results / "infer_registry.jsonl").write_text(
        _registry_line("drcnet_rgs_k16_s010", "success")
        + "\n"
        + _registry_line("extra_row", "success")
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extra"):
        build_table(
            results=results,
            root=tmp_path,
            inventory=inv,
            image_csv=image_csv,
            dti_csv=dti_csv,
        )


@pytest.mark.skipif(not TABLE.is_file(), reason="versioned table not built yet")
def test_versioned_table_matches_recomputed_rows():
    with open(TABLE, newline="", encoding="utf-8") as fh:
        table = {row["id"]: row for row in csv.DictReader(fh)}
    sources = {}
    for name in ("infer_registry.jsonl", "retrain_registry.jsonl"):
        for line in (RESULTS / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                sources[entry["job_id"]] = float(entry["dti_metrics"]["fa_mae"])
    mds = json.loads(
        (RESULTS / "mds2s" / "mds2s_s010" / "dti_metrics.json").read_text()
    )
    sources["mds2s_s010"] = float(mds["fa_mae"])
    for row_id in POST_CHECK_IDS:
        assert row_id in table
        assert float(table[row_id]["fa_mae"]) == pytest.approx(
            sources[row_id], abs=5e-5
        )


def test_write_table_roundtrip(tmp_path):
    row = row_from_run("x", 0.1, _image(), _dti(), noise_seed=NOISE_SEED, label="x")
    path = write_table([row], tmp_path / "t.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert got[0]["id"] == "x"
    assert float(got[0]["psnr_roi"]) == 26.0
