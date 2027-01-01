import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments" / "tesis_cierre_progreso.md"
PLAN = ROOT / ".cursor" / "plans" / "tier_0c_entregable_tesis_e9349e0c.plan.md"
RESULTS = ROOT / "experiments" / "tier0b_results"
BATCH = re.compile(r"^- \[([ x~])\] \*\*Tier 1([a-z]) — (.+?)\*\*(.*)$", re.M)
BATCH_FIELDS = ("Dónde:", "Qué:", "Hecho cuando:", "Depende de:")
PDF_HOLD = "No se envía el PDF al asesor hasta cerrar Tier 1a"


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^##+ {re.escape(heading)}.*$", text, re.M)
    assert match, heading
    start = match.end()
    nxt = re.search(r"^##+ ", text[start:], re.M)
    return text[start : start + nxt.start()] if nxt else text[start:]


def _links(text: str) -> list[str]:
    return re.findall(r"\]\(([^)]+)\)", text)


def _tier1_batches(text: str) -> dict[str, tuple[str, str]]:
    found = BATCH.findall(_section(text, "Tier 1"))
    ids = [letter for _, letter, _, _ in found]
    if len(ids) != len(set(ids)):
        raise ValueError(f"tier1_duplicate_batch {ids}")
    return {letter: (state, body) for state, letter, _, body in found}


def _csv_rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_ledger_tracks_t0c():
    text = LEDGER.read_text()
    t0c = _section(text, "Tier 0c")
    boxes = re.findall(r"^- \[[ x~]\] ", t0c, re.M)
    assert len(boxes) == 11, boxes
    assert "Regla de calidad" in t0c
    assert "Evaluación 3" in text
    assert PLAN.name in text
    assert "Tier 0c" in text.split("## Changelog", 1)[1]
    assert PLAN.is_file()
    for rel in _links(t0c) + _links(_section(text, "Evaluación 3")):
        if rel.startswith(("http", "#")):
            continue
        target = (LEDGER.parent / rel).resolve()
        assert target.exists(), rel


def test_t0c_is_closed():
    text = LEDGER.read_text()
    t0c = _section(text, "Tier 0c")
    boxes = re.findall(r"^- \[([ x~])\] ", t0c, re.M)
    assert boxes == ["x"] * 11, boxes
    report = __import__("json").loads(
        (ROOT / "experiments" / "tier0b_results" / "direction_audit.json").read_text()
    )
    assert report["n_rows"] == 45
    assert report["n_fail"] == 0


def test_tier1_batches_are_well_formed():
    batches = _tier1_batches(LEDGER.read_text())
    assert list(batches) == list("abcdefghijklmnop")
    for letter, (_, body) in batches.items():
        for field in BATCH_FIELDS:
            assert field in body, (letter, field)
        needs = re.findall(r"\b1([a-z])\b", body.split("Depende de:", 1)[1])
        assert all(need < letter for need in needs), (letter, needs)


def test_tier1_gpu_batches_state_hours():
    batches = _tier1_batches(LEDGER.read_text())
    gpu = [
        letter
        for letter, (_, body) in batches.items()
        if "Lightning" in body.split("Qué:", 1)[0]
    ]
    assert gpu, "no Lightning batch found"
    for letter in gpu:
        where = batches[letter][1].split("Qué:", 1)[0]
        assert re.search(r"\d+(\.\d+)? h de L4", where), (letter, where)


def test_closed_tier0c_is_not_in_progress():
    text = LEDGER.read_text()
    assert "Tier 0c (en curso)" not in text
    plans = _section(text, "Registro de planes")
    row = next(
        line for line in plans.splitlines() if "tier_0c_entregable_tesis" in line
    )
    assert row.rstrip().endswith("| Completado |"), row


def test_pdf_waits_for_1a():
    text = LEDGER.read_text()
    state, _ = _tier1_batches(text)["a"]
    snapshot = _section(text, "Estado actual")
    if state != "x":
        assert PDF_HOLD in snapshot
    else:
        assert PDF_HOLD not in snapshot


def test_1b_links_its_report():
    text = LEDGER.read_text()
    state, body = _tier1_batches(text)["b"]
    if state == "x":
        assert "intensity_bias.json" in body
        assert (RESULTS / "intensity_bias.json").is_file()


def test_1c_links_its_reports():
    text = LEDGER.read_text()
    state, body = _tier1_batches(text)["c"]
    if state == "x":
        assert "intensity_bias.json" in body
        assert "ssim_mask_split.json" in body
        assert "máscara" in body
        assert (RESULTS / "intensity_bias.json").is_file()
        assert (RESULTS / "ssim_mask_split.json").is_file()


def test_1p_links_its_report():
    text = LEDGER.read_text()
    state, body = _tier1_batches(text)["p"]
    if state == "x":
        assert "ssim_mask_split.json" in body
        assert "tier_1p_ssim_2d_3d" in body
        assert (RESULTS / "ssim_mask_split.json").is_file()
        plan = ROOT / ".cursor" / "plans" / "tier_1p_ssim_2d_3d_10b5f79d.plan.md"
        assert plan.is_file()


def test_1d_links_its_plan():
    text = LEDGER.read_text()
    state, body = _tier1_batches(text)["d"]
    if state == "x":
        assert "54" in body
        assert "inference_variants" in body
        assert "tier_1d_manifest_seguro" in body
        plan = ROOT / ".cursor" / "plans" / "tier_1d_manifest_seguro_767c9720.plan.md"
        assert plan.is_file()
        assert "Tier 1d" in text.split("## Changelog", 1)[1]


def test_evaluation4_matches_sources():
    table = {row["id"]: row for row in _csv_rows("dbrain_v2_table.csv")}
    p2s = float(table["p2s_s010"]["psnr_roi"])
    text = _section(LEDGER.read_text(), "Evaluación 4")
    rows = _csv_rows("seed_replicates.csv")
    for name in ("DRCNet", "Restormer"):
        rgs = [float(row["rgs_psnr_roi"]) for row in rows if row["backbone"] == name]
        assert len(rgs) == 3
        assert f"{name}: {sum(value > p2s for value in rgs)} de 3" in text
        assert f"{max(rgs) - min(rgs):.2f} dB" in text
