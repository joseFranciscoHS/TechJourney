"""Supervised rows train against the clean target with the channel left visible."""

import importlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from utils.experiment_runtime import apply_overrides, validate_supervised_settings
from utils.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
REAL_NII = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_14_HCP_nless.nii"
REAL_BVECS = ROOT / "dbrain" / "D_BRAIN_b2500_6_60_HCP_b_matrix.txt"


def _pair(n_vols=6, spatial=4):
    noisy = np.zeros((spatial, spatial, spatial, n_vols), np.float32)
    for vol_idx in range(n_vols):
        noisy[..., vol_idx] = float(vol_idx + 1)
    return noisy, noisy + 100.0


def _dataset(pkg):
    return importlib.import_module(f"{pkg}.data").TrainingDataSet


@pytest.mark.parametrize("pkg", ["drcnet_hybrid_rgs", "restormer_hybrid_rgs"])
@pytest.mark.parametrize("mode", ["rgs", "sequential"])
def test_supervised_returns_clean_target(pkg, mode):
    noisy, clean = _pair()
    dataset = _dataset(pkg)(
        data=noisy,
        patch_size=(3, 2, 2, 2),
        step=2,
        mask_p=0.5,
        clean_data=clean,
        shell_sampling_mode=mode,
        num_input_volumes=3,
        target_channel=2,
        sample_rng_seed=123,
        supervised=True,
    )
    for index in range(len(dataset)):
        model_input, mask, target, _orientation = dataset[index]
        assert torch.all(mask == 1)
        torch.testing.assert_close(target[0], model_input[2] + 100.0)


@pytest.mark.parametrize("pkg", ["drcnet_hybrid_rgs", "restormer_hybrid_rgs"])
def test_supervised_requires_matching_clean_data(pkg):
    noisy, clean = _pair()
    with pytest.raises(ValueError, match="supervised_requires_clean_data"):
        _dataset(pkg)(
            data=noisy,
            patch_size=(3, 2, 2, 2),
            step=2,
            shell_sampling_mode="rgs",
            num_input_volumes=3,
            target_channel=2,
            supervised=True,
        )
    with pytest.raises(ValueError, match="supervised_requires_clean_data"):
        _dataset(pkg)(
            data=noisy,
            patch_size=(3, 2, 2, 2),
            step=2,
            clean_data=clean[..., :5],
            shell_sampling_mode="rgs",
            num_input_volumes=3,
            target_channel=2,
            supervised=True,
        )


def test_drcnet_supervised_rejects_angular():
    noisy, clean = _pair()
    with pytest.raises(ValueError, match="supervised_requires_hybrid"):
        _dataset("drcnet_hybrid_rgs")(
            data=noisy,
            patch_size=(3, 2, 2, 2),
            step=2,
            clean_data=clean,
            shell_sampling_mode="rgs",
            num_input_volumes=3,
            target_channel=2,
            objective_mode="angular",
            supervised=True,
        )


def test_self_supervised_target_still_noisy():
    noisy, clean = _pair()
    dataset = _dataset("drcnet_hybrid_rgs")(
        data=noisy,
        patch_size=(3, 2, 2, 2),
        step=2,
        mask_p=0.5,
        clean_data=clean,
        shell_sampling_mode="rgs",
        num_input_volumes=3,
        target_channel=2,
        sample_rng_seed=123,
        supervised=False,
    )
    model_input, mask, target, _orientation = dataset[0]
    assert float(target.max()) < 50
    torch.testing.assert_close(model_input[2], target[0] * mask[0])


@pytest.mark.parametrize(
    "module",
    ["drcnet_hybrid_rgs.run", "restormer_hybrid_rgs.run"],
)
def test_training_kwargs_forward_supervised(module):
    runner = importlib.import_module(module)
    package = module.split(".", maxsplit=1)[0]
    cfg = load_config(str(ROOT / "src" / package / "config.yaml"))
    apply_overrides(cfg, ["dbrain.train.supervised=true"])
    assert runner._training_sample_kwargs(cfg.dbrain)["supervised"] is True


def _job_settings(job_id):
    loaded = yaml.safe_load(
        (ROOT / "experiments" / "paper_manifest_final.yaml").read_text()
    )
    jobs = loaded["jobs"] if isinstance(loaded, dict) else loaded
    job = next(item for item in jobs if item["id"] == job_id)
    cmd = [str(token) for token in job["command"]]
    package = cmd[cmd.index("-m") + 1].split(".", maxsplit=1)[0]
    cfg = load_config(str(ROOT / "src" / package / "config.yaml"))
    apply_overrides(
        cfg, [cmd[i + 1] for i, token in enumerate(cmd) if token == "--set"]
    )
    return cfg.dbrain


def test_validate_supervised_settings():
    settings = _job_settings("drcnet_dbrain_supervised_upperbound_final")
    assert validate_supervised_settings(settings, "dbrain", supports_clean_target=True)

    masked = _job_settings("drcnet_dbrain_rgs_final")
    masked.train.supervised = True
    with pytest.raises(ValueError, match="supervised_requires_unmasked_inference"):
        validate_supervised_settings(masked, "dbrain", supports_clean_target=True)
    with pytest.raises(ValueError, match="supervised_not_supported_by_runner"):
        validate_supervised_settings(settings, "dbrain", supports_clean_target=False)
    with pytest.raises(ValueError, match="supervised_requires_clean_reference"):
        validate_supervised_settings(settings, "stanford", supports_clean_target=True)

    angular = _job_settings("drcnet_dbrain_supervised_upperbound_final")
    angular.train.objective_mode = "angular"
    with pytest.raises(ValueError, match="supervised_requires_hybrid_objective"):
        validate_supervised_settings(angular, "dbrain", supports_clean_target=True)

    off = _job_settings("drcnet_dbrain_rgs_final")
    assert (
        validate_supervised_settings(off, "dbrain", supports_clean_target=True) is False
    )


def test_supervised_manifest_jobs_valid():
    for job_id in (
        "drcnet_dbrain_supervised_upperbound_final",
        "restormer_dbrain_supervised_upperbound_final",
    ):
        settings = _job_settings(job_id)
        assert validate_supervised_settings(
            settings, "dbrain", supports_clean_target=True
        )
        assert (
            int(settings.reconstruct.n_context_samples)
            * int(settings.reconstruct.n_preds)
            == 192
        )


@pytest.mark.skipif(
    os.environ.get("DWMRI_REAL_DATA") != "1",
    reason="set DWMRI_REAL_DATA=1 to check a real D-Brain supervised patch",
)
def test_supervised_dataset_real_dbrain():
    if not REAL_NII.is_file() or not REAL_BVECS.is_file():
        pytest.skip("real D-Brain phantom is not in dbrain/")
    from utils.data import DBrainDataLoader

    original, noisy = DBrainDataLoader(
        nii_path=str(REAL_NII),
        bvecs_path=str(REAL_BVECS),
        bvalue=2500,
        noise_sigma=0.1,
        noise_seed=91021,
    ).load_data()
    nb0, n_dwi = 6, 60
    original = np.asarray(
        original[:128, :128, :96, nb0 : nb0 + n_dwi], dtype=np.float32
    )
    noisy = np.asarray(noisy[:128, :128, :96, nb0 : nb0 + n_dwi], dtype=np.float32)
    dataset = _dataset("drcnet_hybrid_rgs")(
        data=noisy,
        patch_size=(16, 32, 32, 32),
        step=64,
        mask_p=0.3,
        clean_data=original,
        shell_sampling_mode="rgs",
        num_input_volumes=16,
        target_channel=15,
        sample_rng_seed=91021,
        supervised=True,
    )
    clean_v = np.transpose(original, (3, 0, 1, 2))
    for index in range(5):
        _model_input, mask, target, _orientation = dataset[index]
        assert torch.all(mask == 1)
        patch = target[0].numpy()
        found = False
        for coord in dataset.valid_coords:
            x, y, z = coord
            sl = (slice(x, x + 32), slice(y, y + 32), slice(z, z + 32))
            for vol_idx in range(n_dwi):
                if np.array_equal(patch, clean_v[vol_idx][sl]):
                    found = True
                    break
            if found:
                break
        assert found
