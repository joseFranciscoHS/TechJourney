from decimal import Decimal

import pytest

from paper_eval.paper_tables import (
    MAIN_IDS,
    TEX,
    bold_ids,
    fmt,
    load_table,
    render_tables,
    replace_block,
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
    assert r"\textbf{27.00} & \textbf{0.4914} & 0.0351 & 6.59 & 0.149 & 48.5" in tex
    assert r"$-0.23$ & $-1.10$ & $+13.4\%$ & $+12.7\%$" in tex
