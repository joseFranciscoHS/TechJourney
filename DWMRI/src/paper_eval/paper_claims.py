"""Resolve manuscript prose fragments against D-Brain source metrics."""

import json
import math
from decimal import Decimal
from string import Template

import yaml

from paper_eval.paper_tables import FORMATS, KS, RESULTS, ROOT, fmt, rgs_id

CLAIMS = ROOT / "experiments" / "paper_claims_v2.yaml"


def _resolve(spec, table, edges, crop_voxels):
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
                name: _resolve(spec, table, edges, crop_voxels)
                for name, spec in fields.items()
            }
        )
    return rendered
