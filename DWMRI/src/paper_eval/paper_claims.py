"""Resolve manuscript prose fragments against D-Brain source metrics."""

import csv
import json
import math
from decimal import ROUND_FLOOR, Decimal
from string import Template

import yaml

from paper_eval.paper_tables import (
    BACKBONES,
    DIMENSIONS,
    FORMATS,
    KS,
    MAXIMIZE,
    RESULTS,
    ROOT,
    SSIM_REPORT,
    fmt,
    rgs_id,
    with_in_mask,
)

CLAIMS = ROOT / "experiments" / "paper_claims_v2.yaml"
SEED_CSV = RESULTS / "seed_replicates.csv"
SEED_REGISTRY = RESULTS / "seed_registry.jsonl"
BIAS_REPORT = RESULTS / "intensity_bias.json"
PRIMARY_SEED = "91021"  # training seed of every row in dbrain_v2_table.csv
COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six")
SEED_OPS = {
    "seed_min",
    "seed_max",
    "seed_spread",
    "seed_wins",
    "sweep_spread",
}
RUN_FORMATS = {
    "bias": (4, 1),
    "excess_bias": (4, 1),
    "bias_share": (0, 100),
    "ssim_roi": (4, 1),
    "ssim_in_mask": (4, 1),
}
LOWER_IS_BETTER = {"mse_roi", "error_variance"}
RUN_OPS = {
    "run_value",
    "run_min",
    "run_max",
    "run_above_floor",
    "pair_wins",
    "pair_gain_min",
    "pair_gain_max",
    "lost_pairs",
    "lost_bias_pct",
    "outside_mask_pct",
    "run_gap",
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


def load_run_report(table, bias=BIAS_REPORT, ssim=SSIM_REPORT):
    """The 12 seed runs and 5 references, with bias and split SSIM per id."""
    docs = [
        json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        for path in (bias, ssim)
    ]
    protocol = [(d["sigma"], d["noise_seed"], d["roi_voxels"]) for d in docs]
    if protocol[0] != protocol[1]:
        raise ValueError(f"run_protocol_mismatch {protocol}")
    split = {row["id"]: row for row in docs[1]["runs"]}
    if len(split) != 12 or split.keys() != {row["id"] for row in docs[0]["runs"]}:
        raise ValueError("run_ids_mismatch")
    rows = {row["id"]: dict(row) for row in docs[0]["references"] + docs[0]["runs"]}
    for row_id, row in rows.items():
        if row_id in table and int(table[row_id]["roi_voxels"]) != protocol[0][2]:
            raise ValueError(f"run_roi_mismatch {row_id}")
        row["error_variance"] = row["mse_roi"] - row["bias"] ** 2
    for row_id, row in split.items():
        if row["ssim_roi"] != rows[row_id]["ssim_roi"]:
            raise ValueError(f"run_ssim_mismatch {row_id}")
        rows[row_id]["ssim_in_mask"] = row["ssim_in_mask"]
    arms = with_in_mask(table, ssim)
    for row_id, *_ in DIMENSIONS:
        inside = Decimal(arms[row_id]["ssim_in_mask"])
        row = rows.setdefault(row_id, {"id": row_id, "ssim_in_mask": inside})
        if row["ssim_in_mask"] != inside:
            raise ValueError(f"architecture_run_mismatch {row_id}")
    return {"rows": rows, "outside_pct": docs[1]["outside_mask_pct"]}


def run_pairs(rows):
    """(rgs, sequential) per backbone and training seed. Gains are rgs - sequential."""
    by_key = {
        (r["backbone"], r["seed"], r["sampling"]): r
        for r in rows.values()
        if "sampling" in r
    }
    pairs = [
        (row, by_key[name, seed, "sequential"])
        for (name, seed, mode), row in by_key.items()
        if mode == "rgs"
    ]
    if len(pairs) != 6:
        raise ValueError(f"run_pairs {len(pairs)}")
    return pairs


def _seed_runs(rows):
    chosen = [row for row in rows.values() if "sampling" in row]
    if len(chosen) != 12:
        raise ValueError(f"run_rows {len(chosen)}")
    return chosen


def _format_run(metric, value):
    digits, scale = RUN_FORMATS[metric]
    text = fmt(value, digits, scale)
    if metric == "bias" and Decimal(text) > 0:
        return "+" + text
    return text


def _resolve_run(spec, report):
    operation, metric, *ids = spec
    rows = report["rows"]
    if operation == "outside_mask_pct":
        return fmt(report["outside_pct"], 0)
    if operation == "run_gap":  # unsigned: the prose states the direction
        if len(ids) < 2:
            raise ValueError("run_gap_needs_two_rows")
        values = [rows[row_id][metric] for row_id in ids]
        return _format_run(metric, max(values) - min(values))
    if operation == "run_value":
        (row_id,) = ids
        return _format_run(metric, rows[row_id][metric])
    if operation in {"run_min", "run_max", "run_above_floor"}:
        chosen = [rows[row_id] for row_id in ids] if ids else _seed_runs(rows)
        if operation == "run_above_floor":
            return COUNT_WORDS[sum(row["excess_bias"] > 0 for row in chosen)]
        pick = min if operation == "run_min" else max
        return _format_run(metric, pick(row[metric] for row in chosen))
    pairs = run_pairs(rows)
    if operation == "pair_wins":
        wins = sum(
            (rgs[metric] < seq[metric])
            if metric in LOWER_IS_BETTER
            else (rgs[metric] > seq[metric])
            for rgs, seq in pairs
        )
        return COUNT_WORDS[wins]
    if operation in {"pair_gain_min", "pair_gain_max"}:
        gains = [rgs[metric] - seq[metric] for rgs, seq in pairs]
        pick = min if operation == "pair_gain_min" else max
        return _format_run(metric, pick(gains))
    lost = [(rgs, seq) for rgs, seq in pairs if rgs["mse_roi"] > seq["mse_roi"]]
    if operation == "lost_pairs":
        return COUNT_WORDS[len(lost)]
    if operation == "lost_bias_pct":
        if not lost:
            raise ValueError("lost_pairs_empty")
        shares = [
            100
            * (rgs["bias"] ** 2 - seq["bias"] ** 2)
            / (rgs["mse_roi"] - seq["mse_roi"])
            for rgs, seq in lost
        ]
        return str(min(shares).quantize(Decimal(1), ROUND_FLOOR))
    raise ValueError(f"Unknown claim operation: {operation}")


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
    runs = load_run_report(table)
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
                name: (
                    _resolve_run(spec, runs)
                    if spec[0] in RUN_OPS
                    else _resolve(spec, table, edges, crop_voxels, seeds)
                )
                for name, spec in fields.items()
            }
        )
    return rendered
