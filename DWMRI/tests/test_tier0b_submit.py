"""CPU tests for the Tier 0b Lightning submitter. No network and no login."""

import importlib
import sys

import pytest

from paper_eval.tier0b_submit import (
    BVECS,
    EXPECTED_SHAPE,
    NIFTI,
    ROOT,
    gate_lines,
    gpu_command,
    job_name,
    parse_probe,
    probe_command,
    submit_gpu,
    submit_if_free,
)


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
