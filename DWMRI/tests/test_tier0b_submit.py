"""CPU tests for the Tier 0b Lightning submitter. No network and no login."""

import importlib
import sys
from pathlib import Path

import pytest

from paper_eval.tier0b_submit import (
    BVECS,
    EXPECTED_SHAPE,
    GATE_PATCHES,
    NIFTI,
    ROOT,
    check_post_source,
    gate_lines,
    gate_patch_script,
    gpu_command,
    job_name,
    parse_probe,
    post_from_job_command,
    probe_command,
    results_uri,
    submit_gpu,
    submit_if_free,
)

REPO = Path(__file__).resolve().parents[1]


def test_parse_probe_shape_ok():
    log = "listing mount\nPROBE_SHAPE 1 2 3 4\nPROBE_SHAPE 128 128 97 66\nPROBE_BVECS_OK\n"
    assert parse_probe(log) == EXPECTED_SHAPE


def test_errno5_does_not_select_l4():
    calls = []
    with pytest.raises(ValueError, match="Errno 5"):
        submit_gpu("OSError: [Errno 5] Input/output error\n", calls.append)
    assert calls == []


def test_wrong_shape_raises():
    log = "PROBE_SHAPE 128 128 96 66\nPROBE_BVECS_OK\n"
    with pytest.raises(ValueError, match="128, 128, 96, 66"):
        parse_probe(log)


def test_gpu_command_stops_between_waves():
    cmd = gpu_command()
    assert "set -euo pipefail" in cmd
    assert f"cd {ROOT}" in cmd
    smoke = cmd.index("tier0b_gates --stage smoke")
    infer = cmd.index("STAGE=infer")
    infer_gate = cmd.index("tier0b_gates --stage infer")
    retrain = cmd.index("STAGE=retrain")
    assert smoke < infer < infer_gate < retrain
    assert "STAGE=post" not in cmd


def test_probe_command_opens_s3_paths():
    cmd = probe_command()
    assert NIFTI in cmd
    assert BVECS in cmd
    assert "nib.load" in cmd


def test_running_job_name_is_refused():
    calls = []
    with pytest.raises(ValueError, match="tier0b-l4"):
        submit_if_free(
            name="tier0b-l4",
            existing_status="Running",
            job_run=calls.append,
            machine="L4",
            command="true",
        )
    assert calls == []


def test_sdk_import_is_lazy():
    sys.modules.pop("lightning_sdk", None)
    sys.modules.pop("paper_eval.tier0b_submit", None)
    import paper_eval.tier0b_submit as mod

    importlib.reload(mod)
    assert "lightning_sdk" not in sys.modules


def test_gate_lines_extracts_summaries():
    log = (
        "noise\n"
        "smoke: PASS=12 WARN=1 FAIL=0 gpu_hours=0.40 rows=x\n"
        "not a gate\n"
        "infer: PASS=29 WARN=0 FAIL=0 gpu_hours=12.00 rows=-\n"
    )
    assert gate_lines(log) == [
        "smoke: PASS=12 WARN=1 FAIL=0 gpu_hours=0.40 rows=x",
        "infer: PASS=29 WARN=0 FAIL=0 gpu_hours=12.00 rows=-",
    ]


def test_gate_lines_matches_print_summary(capsys):
    from paper_eval.tier0b_gates import _print_summary

    _print_summary(
        {
            "stage": "smoke",
            "counts": {"PASS": 3, "WARN": 0, "FAIL": 0},
            "gpu_hours": 0.4,
            "flagged_rows": [],
        }
    )
    assert gate_lines(capsys.readouterr().out) == [
        "smoke: PASS=3 WARN=0 FAIL=0 gpu_hours=0.40 rows=-"
    ]


def test_probe_retry_name_uses_suffix():
    base = job_name("tier0b-probe-cpu", "d13")
    assert f"{base}-retry" == "tier0b-probe-cpu-d13-retry"
    assert f"{base}-retry" != "tier0b-probe-cpu-retry"


def test_gate_patches_match_repo():
    text = (REPO / "src" / "paper_eval" / "tier0b_gates.py").read_text(encoding="utf-8")
    for old, new in GATE_PATCHES:
        assert text.count(new) == 1
        assert old not in text


def _patch_body() -> str:
    script = gate_patch_script()
    start = script.index("\n") + 1
    end = script.rindex("PY")
    return script[start:end]


def test_gate_patch_script_applies(tmp_path, monkeypatch, capsys):
    target = tmp_path / "tier0b_gates.py"
    target.write_text(
        "\n".join(old for old, _new in GATE_PATCHES) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("GATE_FILE", str(target))
    namespace = {}
    exec(_patch_body(), namespace)  # noqa: S102 — the job runs this same script
    assert "patched 4" in capsys.readouterr().out
    text = target.read_text(encoding="utf-8")
    for _old, new in GATE_PATCHES:
        assert new in text
    missing = tmp_path / "missing.py"
    missing.write_text("print('no anchors')\n", encoding="utf-8")
    monkeypatch.setenv("GATE_FILE", str(missing))
    with pytest.raises(SystemExit, match="gate patch anchor missing"):
        exec(_patch_body(), {})  # noqa: S102


def test_post_from_job_command_order():
    cmd = post_from_job_command("tier0b-l4-d13d")
    assert "set -euo pipefail" in cmd
    assert f"cd {ROOT}" in cmd
    assert "test -d /teamspace/jobs/tier0b-l4-d13d/TechJourney/DWMRI/tmp/tier0b" in cmd
    assert "/artifacts/" not in cmd
    assert "chmod -R u+w tmp/tier0b" in cmd
    patch = cmd.index("gate patch anchor missing")
    retrain = cmd.index("tier0b_gates --stage retrain")
    assert cmd.index("chmod -R u+w tmp/tier0b") < patch
    post = cmd.index("STAGE=post")
    post_gate = cmd.index("tier0b_gates --stage post")
    assert patch < retrain < post < post_gate
    assert "STAGE=infer" not in cmd
    assert "STAGE=retrain" not in cmd
    assert "ln -s /teamspace/s3_folders/dwmri-dataset dbrain" in cmd


def test_check_post_source():
    with pytest.raises(ValueError, match="Running"):
        check_post_source("Running")
    check_post_source("Failed")
    check_post_source("Completed")


def test_results_uri():
    assert results_uri("josesepulveda-org/personal", "tier0b-post-cpu-d20") == (
        "lit://josesepulveda-org/personal/jobs/tier0b-post-cpu-d20/"
        "TechJourney/DWMRI/tmp/tier0b/tier0b_results.tgz"
    )
