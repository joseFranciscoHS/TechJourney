import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments" / "tesis_cierre_progreso.md"
PLAN = ROOT / ".cursor" / "plans" / "tier_0c_entregable_tesis_e9349e0c.plan.md"


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^##+ {re.escape(heading)}.*$", text, re.M)
    assert match, heading
    start = match.end()
    nxt = re.search(r"^##+ ", text[start:], re.M)
    return text[start : start + nxt.start()] if nxt else text[start:]


def _links(text: str) -> list[str]:
    return re.findall(r"\]\(([^)]+)\)", text)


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
