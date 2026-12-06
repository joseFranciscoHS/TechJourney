"""The Tier 0b batch emits driver jobs that keep checkpoints, passes, and paths."""

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

from mds2s.evaluation import NATIVE_NPY
from paper_eval.dbrain_dti_rows import load_inventory
from paper_eval.dbrain_image_rows import validate_image_inventory
from paper_eval.tier0b_batch import (
    BEST,
    EXPECTED_PASSES,
    HYBRID_MODULES,
    SMOKE_ROWS,
    build_infer_job,
    build_mds2s_job,
    build_wave,
    effective_settings,
    mds2s_checkpoint,
    mds2s_id,
    module_of,
    passes_per_volume,
    promote,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def lightning_root(tmp_path):
    inv = load_inventory(ROOT / "experiments" / "dbrain_dti_rows.yaml")
    for row in inv["rows"]:
        if row.get("checkpoint"):
            ckpt = tmp_path / row["checkpoint"] / BEST
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"w")
    jobs = __import__(
        "paper_eval.tier0b_batch", fromlist=["load_manifest_jobs"]
    ).load_manifest_jobs(ROOT / "experiments" / "paper_manifest_final.yaml")
    return tmp_path, inv, jobs


def _wave(fx, wave, **kw):
    root, inv, jobs = fx
    return build_wave(
        wave,
        inv,
        jobs,
        data_root=root,
        out_root=root / "tmp" / "tier0b" / wave,
        exp_id=f"t_{wave}",
        src_root=ROOT / "src",
        **kw,
    )


def test_infer_wave_covers_pending_lightning_rows(lightning_root):
    ids = {job["id"] for job in _wave(lightning_root, "infer")}
    hybrid = {
        row["id"]
        for row in lightning_root[1]["rows"]
        if row["status"] == "pending_lightning" and not row["id"].startswith("mds2s_")
    }
    assert len(hybrid) == 24 and hybrid <= ids
    assert {"mds2s_s010", "mds2s_s010_mcdropout"} <= ids


def test_infer_command_uses_inventory_checkpoint(lightning_root):
    root, inv, _jobs = lightning_root
    by_id = {row["id"]: row for row in inv["rows"]}
    for job in _wave(lightning_root, "infer"):
        cmd = job["command"]
        if not job["id"].startswith("mds2s_") and "--checkpoint" in cmd:
            row = by_id[job["id"]]
            assert (
                Path(cmd[cmd.index("--checkpoint") + 1])
                == (root / row["checkpoint"] / BEST).resolve()
            )


def test_infer_output_root_never_reuses_row_root(lightning_root):
    root, inv, _jobs = lightning_root
    by_id = {row["id"]: row for row in inv["rows"]}
    for job in _wave(lightning_root, "infer"):
        cmd = job["command"]
        if "--output-root" not in cmd:
            continue
        out = Path(cmd[cmd.index("--output-root") + 1])
        assert out == (root / "tmp" / "tier0b" / "infer" / "rows" / job["id"]).resolve()
        assert out != (root / by_id[job["id"]]["output_root"]).resolve()


def test_emitted_paths_absolute_and_cwd_src(lightning_root):
    root = lightning_root[0]
    for job in _wave(lightning_root, "infer"):
        assert job["append_registry_flags"] is False
        assert job["cwd"] == str(root.resolve() / "src")
        cmd = job["command"]
        for flag in ("--checkpoint", "--output-root", "--registry-path"):
            if flag in cmd:
                assert Path(cmd[cmd.index(flag) + 1]).is_absolute()


def test_batch_sets_only_touch_reconstruct(lightning_root):
    _root, inv, jobs = lightning_root
    by_id = {row["id"]: row for row in inv["rows"]}
    for job in _wave(lightning_root, "infer"):
        if module_of(job["command"]) not in HYBRID_MODULES:
            continue
        original = [str(token) for token in jobs[by_id[job["id"]]["job"]]["command"]]
        cmd = job["command"]
        assert cmd[: len(original)] == original
        extra = cmd[len(original) :]
        added = [extra[i + 1] for i, token in enumerate(extra) if token == "--set"]
        assert added
        assert all(item.startswith("dbrain.reconstruct.") for item in added)
        assert (
            passes_per_volume(effective_settings(cmd, ROOT / "src")) == EXPECTED_PASSES
        )


def test_require_checkpoints_lists_all_missing(lightning_root):
    root, inv, _jobs = lightning_root
    missing = ("drcnet_rgs_k16_s010", "plain_cnn_2d_k16")
    by_id = {row["id"]: row for row in inv["rows"]}
    for row_id in missing:
        (root / by_id[row_id]["checkpoint"] / BEST).unlink()
    with pytest.raises(FileNotFoundError, match="batch_missing_checkpoints") as exc:
        _wave(lightning_root, "infer")
    for row_id in missing:
        assert row_id in str(exc.value)


def test_blocked_or_wrong_status_rows_rejected(lightning_root):
    root, inv, jobs = lightning_root
    out = root / "tmp" / "out"
    blocked = copy.deepcopy(
        next(row for row in inv["rows"] if row["id"] == "drcnet_rgs_k16_s010")
    )
    blocked["blocked_by"] = ["not yet"]
    with pytest.raises(ValueError, match="batch_row_not_runnable"):
        build_infer_job(
            blocked,
            jobs[blocked["job"]],
            data_root=root,
            out_root=out,
            exp_id="t",
        )
    ready = copy.deepcopy(next(row for row in inv["rows"] if row["status"] == "ready"))
    with pytest.raises(ValueError, match="batch_row_not_runnable"):
        build_infer_job(
            ready, jobs[ready["job"]], data_root=root, out_root=out, exp_id="t"
        )


def test_smoke_wave_three_rows_one_pass(lightning_root):
    emitted = _wave(lightning_root, "smoke")
    assert [job["id"] for job in emitted] == [
        f"{row_id}__smoke" for row_id in SMOKE_ROWS
    ]
    for job in emitted:
        assert passes_per_volume(effective_settings(job["command"], ROOT / "src")) == 1


def test_retrain_wave_never_resumes_or_skips(lightning_root):
    root = lightning_root[0]
    retrain_root = (root / "tmp" / "tier0b" / "retrain" / "retrain_root").resolve()
    for job in _wave(lightning_root, "retrain"):
        cmd = job["command"]
        assert "--resume" not in cmd
        assert "--skip-train" not in cmd
        if "--output-root" in cmd:
            assert Path(cmd[cmd.index("--output-root") + 1]) == retrain_root


def test_mds2s_sigma_segments_and_search_order(tmp_path):
    assert [mds2s_id(sigma) for sigma in (0.05, 0.1, 0.15, 0.2)] == [
        "mds2s_s005",
        "mds2s_s010",
        "mds2s_s015",
        "mds2s_s020",
    ]
    leaf = Path(
        "bvalue_2500",
        "num_volumes_60",
        "noise_sigma_0.15",
        "learning_rate_0.0001",
        BEST,
    )
    second = tmp_path / "src" / "mds2s" / "checkpoints" / "dbrain" / leaf
    second.parent.mkdir(parents=True)
    second.write_bytes(b"a")
    assert mds2s_checkpoint(tmp_path, 0.15) == second.resolve()
    first = (
        tmp_path
        / "tmp"
        / "paper_final_k16_out"
        / "mds2s"
        / "checkpoints"
        / "dbrain"
        / leaf
    )
    first.parent.mkdir(parents=True)
    first.write_bytes(b"b")
    assert mds2s_checkpoint(tmp_path, 0.15) == first.resolve()
    assert "noise_sigma_0.1" in str(first).replace("0.15", "0.1")
    assert mds2s_checkpoint(tmp_path, 0.2) is None
    pinned = mds2s_checkpoint(tmp_path, 0.1)
    assert pinned is None or "noise_sigma_0.10" not in str(pinned)


def test_mds2s_retrain_rejects_sigma_mismatch(tmp_path):
    job = {
        "id": "mds2s_wrong",
        "command": [
            "python",
            "-m",
            "mds2s.run",
            "--noise-sigma",
            "0.2",
            "--dataset",
            "dbrain",
        ],
    }
    with pytest.raises(ValueError, match="mds2s_train_job_sigma_mismatch"):
        build_mds2s_job(
            0.15,
            data_root=tmp_path,
            out_root=tmp_path / "out",
            train_job=job,
        )


def test_out_root_outside_data_root_rejected(lightning_root):
    root, inv, jobs = lightning_root
    with pytest.raises(ValueError, match="batch_path_outside_data_root"):
        build_wave(
            "smoke",
            inv,
            jobs,
            data_root=root,
            out_root=Path("/tmp/tier0b-outside"),
            exp_id="t",
            src_root=ROOT / "src",
        )


def test_driver_keeps_emitted_command_and_cwd(lightning_root):
    spec = importlib.util.spec_from_file_location(
        "exp_driver", ROOT / "experiments" / "driver.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    job = _wave(lightning_root, "smoke")[0]
    assert driver._build_command(job, "exp", "out", "reg") == job["command"]
    assert driver._resolve_cwd(job, "unused") == job["cwd"]


def test_promote_marks_only_rows_with_arrays(tmp_path):
    inv = load_inventory(ROOT / "experiments" / "dbrain_dti_rows.yaml")
    image_inv = yaml.safe_load(
        (ROOT / "experiments" / "dbrain_image_rows.yaml").read_text(encoding="utf-8")
    )
    src = tmp_path / "infer"
    for row_id in ("drcnet_rgs_k16_s010", "restormer_film_k16"):
        path = src / "arrays" / row_id / f"denoised_{row_id}.npy"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"a")
    native = src / "arrays" / "mds2s_s010" / NATIVE_NPY
    native.parent.mkdir(parents=True)
    native.write_bytes(b"n")
    dti, image, dti_ids, image_ids = promote(inv, image_inv, [src], tmp_path)
    assert set(dti_ids) == {"drcnet_rgs_k16_s010", "restormer_film_k16"}
    assert image_ids == ["mds2s_s010"]
    written = tmp_path / "dti.yaml"
    written.write_text(yaml.safe_dump(dti, sort_keys=False), encoding="utf-8")
    reloaded = load_inventory(written)
    by_id = {row["id"]: row for row in reloaded["rows"]}
    assert by_id["drcnet_rgs_k16_s010"]["status"] == "ready"
    assert by_id["restormer_rgs_k16_s010"]["status"] == "pending_lightning"
    assert by_id["drcnet_film_k16"]["status"] == "pending_retrain"
    validate_image_inventory(image)
    added = next(row for row in image["rows"] if row["id"] == "mds2s_s010")
    assert added["source"]["kind"] == "dwi01_npy"
