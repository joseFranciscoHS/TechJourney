"""Rules a driver manifest must satisfy before anything is launched."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping

from paper_eval.tier0b_batch import (
    HYBRID_MODULES,
    dataset_of,
    effective_settings,
    module_of,
)
from utils.run_paths import training_fingerprint

INFERENCE_KEYS = ("n_context_samples", "n_preds", "mask_p", "seed")


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def inference_variants(jobs: Mapping[str, dict], src_root: Path) -> Dict[str, str]:
    """Jobs that repeat another job's training and change only the inference.

    Same training config and output root means same checkpoint and metrics
    directories: without --skip-train the job trains again, with it the job
    overwrites the metrics of the first one.
    """
    groups: Dict[str, list] = {}
    for job_id, job in jobs.items():
        cmd = [str(token) for token in job["command"]]
        if "-m" not in cmd or module_of(cmd) not in HYBRID_MODULES:
            continue
        settings, dataset = effective_settings(cmd, src_root), dataset_of(cmd)
        key = json.dumps(
            [
                training_fingerprint(settings, runner=module_of(cmd), dataset=dataset),
                settings.train.checkpoint_dir,
                settings.reconstruct.metrics_dir,
                _flag(cmd, "--output-root"),
            ],
            sort_keys=True,
        )
        inference = {k: settings.reconstruct.get(k) for k in INFERENCE_KEYS}
        groups.setdefault(key, []).append((job_id, inference, "--skip-train" in cmd))

    flagged: Dict[str, str] = {}
    for (base_id, base, _), *rest in groups.values():
        for job_id, inference, skips in rest:
            diff = [k for k in INFERENCE_KEYS if inference[k] != base[k]]
            if diff:
                effect = "overwrites_metrics" if skips else "trains"
                flagged[job_id] = f"{effect}:{base_id}:{','.join(diff)}"
    return flagged
