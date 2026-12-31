"""Resolve manuscript prose fragments against D-Brain source metrics."""

import csv
import json
import math
from decimal import Decimal
from string import Template

import yaml

from paper_eval.paper_tables import (
    BACKBONES,
    FORMATS,
    KS,
    MAXIMIZE,
    RESULTS,
    ROOT,
    fmt,
    rgs_id,
)

CLAIMS = ROOT / "experiments" / "paper_claims_v2.yaml"
SEED_CSV = RESULTS / "seed_replicates.csv"
SEED_REGISTRY = RESULTS / "seed_registry.jsonl"
PRIMARY_SEED = "91021"  # training seed of every row in dbrain_v2_table.csv
COUNT_WORDS = ("zero", "one", "two", "three")
SEED_OPS = {
    "seed_min",
    "seed_max",
    "seed_spread",
    "seed_wins",
    "sweep_spread",
}


def load_seed_runs(table, seeds_csv=SEED_CSV, registry=SEED_REGISTRY):
    """K=16 RGS metrics per backbone, one value per training seed."""
    entries = {}
    for line in registry.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[entry["job_id"]] = entry  # last line wins
    runs = {name: {"psnr_roi": [], "fa_mae": []} for name in BACKBONES}
    with seeds_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name, seed = row["backbone"], row["seed"]
            row_id = rgs_id(name, 16)
            ref = table[row_id]
            if seed == PRIMARY_SEED:
                fa = ref["fa_mae"]
            else:
                entry = entries[f"{row_id}_seed{seed}"]
                dti = entry["dti_metrics"]
                if (
                    entry["status"] != "success"
                    or dti["dti_protocol_version"] != int(ref["dti_protocol_version"])
                    or dti["dti_roi_voxels"] != int(ref["roi_voxels"])
                    or entry["train_config"]["noise_seed"] != int(ref["noise_seed"])
                ):
                    raise ValueError(f"seed_run_invalid {row_id} {seed}")
                fa = dti["fa_mae"]
            runs[name]["psnr_roi"].append(Decimal(row["rgs_psnr_roi"]))
            runs[name]["fa_mae"].append(Decimal(str(fa)))
    if any(len(v) != 3 for metrics in runs.values() for v in metrics.values()):
        raise ValueError("replicates_need_three_seeds")
    return runs


def _resolve(spec, table, edges, crop_voxels, seeds=None):
    operation, metric, *ids = spec
    digits, scale = FORMATS[metric]
    if operation == "interior_gain":
        seq, rgs = ids
        (pair,) = (p for p in edges if (p["sequential"], p["rgs"]) == (seq, rgs))
        value = Decimal(str(pair["rgs_metrics"]["interior"])) - Decimal(
            str(pair["sequential_metrics"]["interior"])
        )
    elif operation == "peak_k":
        (name,) = ids
        return str(max(KS, key=lambda k: Decimal(table[rgs_id(name, k)][metric])))
    elif operation in {"outside_roi_min", "outside_roi_max"}:
        shares = [
            100
            * (
                1
                - Decimal(row["mse_roi"])
                * int(row["roi_voxels"])
                / (Decimal(row[metric]) * crop_voxels)
            )
            for row in (table[row_id] for row_id in ids)
        ]
        value = (min if operation.endswith("_min") else max)(shares)
        digits = 0
    elif operation in SEED_OPS:
        if seeds is None:
            raise ValueError("seed_runs_required")
        if operation in {"seed_min", "seed_max", "seed_spread"}:
            (name,) = ids
            lo, hi = min(seeds[name][metric]), max(seeds[name][metric])
            value = {"seed_min": lo, "seed_max": hi, "seed_spread": hi - lo}[operation]
        elif operation == "seed_wins":  # unrounded; direction depends on the metric
            name, baseline = ids
            ref = Decimal(table[baseline][metric])
            wins = sum(
                run > ref if metric in MAXIMIZE else run < ref
                for run in seeds[name][metric]
            )
            return COUNT_WORDS[wins]
        else:
            (name,) = ids
            sweep = [Decimal(table[rgs_id(name, k)][metric]) for k in KS]
            value = max(sweep) - min(sweep)
    else:
        values = [Decimal(table[row_id][metric]) for row_id in ids]
        if operation == "value":
            (value,) = values
        elif operation in {
            "delta",
            "relative",
            "reduction",
            "reduction_1dp",
            "ratio",
            "delta_1dp",
        }:
            a, b = values
            if operation == "ratio":
                value, digits, scale = a / b, 1, 1
            elif operation == "relative":
                value, digits, scale = 100 * (a / b - 1), 1, 1
            elif operation in {"reduction", "reduction_1dp"}:
                value, digits, scale = (
                    100 * (1 - a / b),
                    int(operation.endswith("1dp")),
                    1,
                )
            else:
                value = a - b
                if operation == "delta_1dp":
                    digits = 1
        else:
            raise ValueError(f"Unknown claim operation: {operation}")
    return fmt(value, digits, scale)


def render_claims(table, path=CLAIMS):
    claims = yaml.safe_load(path.read_text(encoding="utf-8"))
    edges = json.loads((RESULTS / "edge_report.json").read_text())["pairs"]
    inventory = yaml.safe_load(
        (ROOT / "experiments" / "dbrain_dti_rows.yaml").read_text()
    )
    crop_voxels = math.prod(inventory["reference"]["crop"])
    seeds = load_seed_runs(table)
    rendered = {}
    for key, claim in claims.items():
        fragment = Template(claim["fragment"])
        fields = claim["values"]
        names = {
            match["named"] or match["braced"]
            for match in fragment.pattern.finditer(fragment.template)
            if match["named"] or match["braced"]
        }
        if names != fields.keys():
            raise ValueError(f"Claim {key} has unmatched placeholders")
        rendered[key] = fragment.substitute(
            {
                name: _resolve(spec, table, edges, crop_voxels, seeds)
                for name, spec in fields.items()
            }
        )
    return rendered
