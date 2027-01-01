"""Inference-only variants of a trained row stay out of the paper manifest."""

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

from paper_eval.benchmark_inference_grid import GridPoint, build_command
from paper_eval.manifest_rules import inference_variants
from paper_eval.tier0b_batch import effective_settings, load_manifest_jobs

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MANIFEST = ROOT / "experiments" / "paper_manifest_final.yaml"
PROTOCOL = ROOT / "experiments" / "paper_protocol_final.yaml"
CHECKLIST = ROOT / "experiments" / "checklist_pruebas_paper.md"
BASE = "drcnet_dbrain_rgs_final"
STANFORD = "drcnet_stanford_rgs_final"


def _with(job, *sets, extra=()):
    cmd = [str(token) for token in job["command"]] + list(extra)
    for item in sets:
        cmd += ["--set", item]
    return {**job, "command": cmd}


def _validator():
    spec = importlib.util.spec_from_file_location(
        "validate_protocol_final",
        ROOT / "experiments" / "validate_protocol_final.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_final_manifest_has_no_inference_variants():
    jobs = load_manifest_jobs(MANIFEST)
    assert inference_variants(jobs, SRC) == {}


def test_rule_names_the_effect():
    base = load_manifest_jobs(MANIFEST)[BASE]
    fewer = "dbrain.reconstruct.n_preds=1"

    trains = {"a": base, "b": _with(base, fewer)}
    assert inference_variants(trains, SRC) == {"b": "trains:a:n_preds"}

    skips = {"a": base, "b": _with(base, fewer, extra=["--skip-train"])}
    assert inference_variants(skips, SRC) == {"b": "overwrites_metrics:a:n_preds"}

    own_root = ["--skip-train", "--output-root", "out/b"]
    isolated = {"a": base, "b": _with(base, fewer, extra=own_root)}
    assert inference_variants(isolated, SRC) == {}


def test_rule_allows_training_differences():
    base = load_manifest_jobs(MANIFEST)[BASE]
    jobs = {
        "a": base,
        "copy": _with(base),
        "mask": _with(base, "dbrain.train.mask_p=0.1", "dbrain.reconstruct.mask_p=0.1"),
        "seed": _with(base, "dbrain.train.seed=91031", "dbrain.reconstruct.seed=91021"),
    }
    assert inference_variants(jobs, SRC) == {}


def test_rule_reads_stanford():
    base = load_manifest_jobs(MANIFEST)[STANFORD]
    jobs = {"a": base, "b": _with(base, "stanford.reconstruct.n_preds=10")}
    assert inference_variants(jobs, SRC) == {"b": "trains:a:n_preds"}


def test_retired_recipes_are_gone():
    jobs = load_manifest_jobs(MANIFEST)
    protocol = yaml.safe_load(PROTOCOL.read_text())
    retired = protocol["matrix"]["retired_recipes"]
    assert len(jobs) == 94
    assert len(retired) == 6
    assert not any(job.get("recipe") in retired for job in jobs.values())
    assert not (set(protocol["matrix"]["ablations"]) & set(retired))


def test_validator_accepts_manifest():
    result = _validator().validate(PROTOCOL, MANIFEST)
    assert result["status"] == "ok"
    assert result["num_jobs"] == 94
    assert result["errors"] == []
    assert result["warnings"] == []


def test_validator_rejects_a_retired_job(tmp_path):
    manifest = yaml.safe_load(MANIFEST.read_text())
    base = next(job for job in manifest["jobs"] if job["id"] == BASE)
    bad = _with(base, "dbrain.reconstruct.n_context_samples=1")
    bad.update(id="sneaky", recipe="n_context_sensitivity")
    manifest["jobs"].append(bad)
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest))

    result = _validator().validate(PROTOCOL, path)
    assert result["status"] == "failed"
    assert "retired_recipe_present:n_context_sensitivity:sneaky" in result["errors"]
    assert any(
        error.startswith("inference_variant_in_manifest:sneaky:trains:")
        for error in result["errors"]
    )


@pytest.mark.parametrize("arch", ["drcnet", "restormer"])
def test_grid_points_reach_the_profile(arch):
    roots = set()
    for n_context, n_preds in ((5, 3), (12, 10)):
        cmd = build_command(
            architecture=arch,
            dataset="dbrain",
            checkpoint="c.pth",
            output_root="out",
            registry_path="r.jsonl",
            point=GridPoint(n_context, n_preds),
        )
        settings = effective_settings(cmd, SRC)
        assert settings.reconstruct.n_context_samples == n_context
        assert settings.reconstruct.n_preds == n_preds
        assert "--skip-train" in cmd
        roots.add(cmd[cmd.index("--output-root") + 1])
    assert len(roots) == 2


def test_grid_rejects_unprefixed_override():
    with pytest.raises(ValueError, match="override_without_dataset_prefix"):
        build_command(
            architecture="drcnet",
            dataset="dbrain",
            checkpoint="c.pth",
            output_root="out",
            registry_path="r.jsonl",
            point=GridPoint(5, 3),
            extra_overrides=["reconstruct.mask_p=0.3"],
        )


def test_paper_overrides_have_dataset_prefix():
    for job in load_manifest_jobs(MANIFEST).values():
        cmd = [str(token) for token in job["command"]]
        if "-m" not in cmd or "--dataset" not in cmd:
            continue
        prefix = cmd[cmd.index("--dataset") + 1] + "."
        for index, token in enumerate(cmd):
            if token == "--set":
                assert cmd[index + 1].startswith(prefix), (job["id"], cmd[index + 1])


def test_checklist_jobs_exist():
    ids = set(load_manifest_jobs(MANIFEST))
    listed = set(re.findall(r"`job_id: ([\w]+)`", CHECKLIST.read_text()))
    assert listed
    assert listed <= ids
