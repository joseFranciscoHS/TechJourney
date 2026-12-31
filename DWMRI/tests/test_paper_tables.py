import json
from decimal import Decimal

import pytest

from paper_eval.paper_tables import (
    DIMENSIONS,
    MAIN_IDS,
    SSIM_REPORT,
    TEX,
    bold_ids,
    fmt,
    load_table,
    render_tables,
    replace_block,
    with_in_mask,
)


def test_tex_tables_match_sources():
    tex = TEX.read_text()
    assert render_tables(tex, load_table()) == tex


def test_md_scale_and_tie():
    assert fmt("0.00007594824", 2, 100000) == "7.59"
    assert fmt("0.00007595000", 2, 100000) == "7.60"
    table = load_table()
    winners = bold_ids(table, "md_mae_mm2_s", MAIN_IDS[2:])
    p2s = Decimal(table["p2s_s010"]["md_mae_mm2_s"])
    drc = Decimal(table["drcnet_rgs_k16_s010"]["md_mae_mm2_s"])
    if p2s < drc:
        assert winners == {"p2s_s010"}
    elif drc < p2s:
        assert winners == {"drcnet_rgs_k16_s010"}
    else:
        assert winners == {"p2s_s010", "drcnet_rgs_k16_s010"}
    # Synthetic tie: equal displayed MD keeps both bold.
    tied = {key: dict(row) for key, row in table.items()}
    tied["p2s_s010"]["md_mae_mm2_s"] = tied["drcnet_rgs_k16_s010"]["md_mae_mm2_s"]
    assert bold_ids(tied, "md_mae_mm2_s", MAIN_IDS[2:]) == {
        "p2s_s010",
        "drcnet_rgs_k16_s010",
    }


def test_rejects_missing_or_duplicate_markers():
    with pytest.raises(ValueError, match="auto_block_not_unique"):
        replace_block("% BEGIN AUTO tab:t\n" * 2 + "% END AUTO tab:t\n", "tab:t", "")


def test_printed_cells():
    tex = TEX.read_text()
    assert r"0.0253 & 7.32 & --" in tex
    assert (
        r"\textbf{27.00} & \textbf{0.4914} & 0.9237 & 0.0351 & 6.59 & 0.149 & 48.5"
        in tex
    )
    assert r"$-0.23$ & $-1.10$ & $+13.4\%$ & $+12.7\%$" in tex


def _write_split(tmp_path, *, drop=False, ssim_delta=0.0, roi=None):
    doc = json.loads(SSIM_REPORT.read_text(encoding="utf-8"))
    if drop:
        doc["architectures"] = doc["architectures"][1:]
    if ssim_delta:
        doc["architectures"][0]["ssim_roi"] = (
            float(doc["architectures"][0]["ssim_roi"]) + ssim_delta
        )
    if roi is not None:
        doc["roi_voxels"] = roi
    path = tmp_path / "ssim_mask_split.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_with_in_mask_rejects_bad_input(tmp_path):
    table = load_table()
    original = {row_id: dict(row) for row_id, row in table.items()}
    with pytest.raises(ValueError, match="architecture_ids_mismatch"):
        with_in_mask(table, _write_split(tmp_path, drop=True))
    with pytest.raises(ValueError, match="architecture_ssim_mismatch"):
        with_in_mask(table, _write_split(tmp_path, ssim_delta=0.01))
    with pytest.raises(ValueError, match="architecture_roi_mismatch"):
        with_in_mask(table, _write_split(tmp_path, roi=1))
    assert table == original
    merged = with_in_mask(table)
    assert "ssim_in_mask" not in table["restormer_2d_k16"]
    assert merged["restormer_2d_k16"]["ssim_in_mask"]


def test_in_mask_bold():
    rows = with_in_mask(load_table())
    ids = tuple(key for key, *_ in DIMENSIONS)
    assert bold_ids(rows, "ssim_roi", ids) == {"restormer_2d_k16"}
    assert bold_ids(rows, "ssim_in_mask", ids) == {"restormer3d_large_k16"}
