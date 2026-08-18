#!/usr/bin/env bash
# DL → MP-PCA cascade (K=16 Hybrid RGS reuse-only).
#
# Reuses existing physical-intensity arrays; applies MP-PCA in fixed [0,1]
# domain; compares cascade vs MP-PCA alone vs DL alone on D-Brain + Stanford.
#
# Output tree:
#   tmp/paper_final_k16_dl_mppca/
#     arrays/<dataset>/<arm>/
#     metrics/<dataset>/<arm>/
#     paper_tables/cascade_summary.csv
#     runs/*.log
#
# Usage (CPU-ok; arrays must already exist on this machine / Lightning mount):
#   bash experiments/rerun_k16_dl_mppca_cascade.sh
#
# Stages (env overrides, default=1):
#   RUN_STANFORD=1   cascade + metrics for Stanford
#   RUN_DBRAIN=1     cascade + metrics for D-Brain
#   RUN_METRICS=1    included in python --stage all; set 0 to cascade-only
#
# Path overrides (fail-fast if missing):
#   STANFORD_ARRAYS  default: tmp/paper_final_k16_stanford_fixels/arrays
#   DBRAIN_ARRAYS    default: tmp/paper_final_k16_dbrain_exports/arrays
#   DBRAIN_NORM_PARAMS default: tmp/paper_final_shared_npy/norm_params.npy
#   RERUN_OUT        default: tmp/paper_final_k16_dl_mppca
#   PATCH_RADIUS     default: 2
#
# RUN_EXPORT is intentionally unsupported (always off) — do not retrain/re-export.
set -euo pipefail

ROOT="${ROOT:-/teamspace/studios/this_studio/TechJourney/DWMRI}"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

export RERUN_OUT="${RERUN_OUT:-$PWD/tmp/paper_final_k16_dl_mppca}"
export EXP_ID="paper_final_k16_dl_mppca"
STANFORD_ARRAYS="${STANFORD_ARRAYS:-$PWD/tmp/paper_final_k16_stanford_fixels/arrays}"
DBRAIN_ARRAYS="${DBRAIN_ARRAYS:-$PWD/tmp/paper_final_k16_dbrain_exports/arrays}"
DBRAIN_NORM_PARAMS="${DBRAIN_NORM_PARAMS:-$PWD/tmp/paper_final_shared_npy/norm_params.npy}"
PATCH_RADIUS="${PATCH_RADIUS:-2}"

RUN_STANFORD="${RUN_STANFORD:-1}"
RUN_DBRAIN="${RUN_DBRAIN:-1}"
RUN_METRICS="${RUN_METRICS:-1}"

mkdir -p "$RERUN_OUT/runs" "$RERUN_OUT/paper_tables"

require() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "MISSING: $path" >&2
    echo "Point STANFORD_ARRAYS / DBRAIN_ARRAYS / DBRAIN_NORM_PARAMS at the Lightning export trees." >&2
    exit 1
  fi
}

require_arm() {
  local root="$1"
  local arm="$2"
  require "$root/$arm/denoised_${arm}.npy"
}

echo "RERUN_OUT=$RERUN_OUT"
echo "STANFORD_ARRAYS=$STANFORD_ARRAYS"
echo "DBRAIN_ARRAYS=$DBRAIN_ARRAYS"
echo "RUN_STANFORD=$RUN_STANFORD RUN_DBRAIN=$RUN_DBRAIN RUN_METRICS=$RUN_METRICS"
echo "PATCH_RADIUS=$PATCH_RADIUS"

STAGE="all"
if [[ "$RUN_METRICS" != "1" ]]; then
  STAGE="cascade"
fi

cd src

if [[ "$RUN_STANFORD" == "1" ]]; then
  require "$STANFORD_ARRAYS"
  for arm in noisy mppca drcnet3d restormer3d; do
    require_arm "$STANFORD_ARRAYS" "$arm"
  done
  require "$STANFORD_ARRAYS/noisy/norm_params.npy"
  require "$STANFORD_ARRAYS/drcnet3d/bvals"
  require "$STANFORD_ARRAYS/drcnet3d/bvecs"

  python -m paper_eval.cascade_mppca \
    --dataset stanford \
    --stanford-src "$STANFORD_ARRAYS" \
    --out-root "$RERUN_OUT" \
    --patch-radius "$PATCH_RADIUS" \
    --stage "$STAGE" \
    2>&1 | tee "$RERUN_OUT/runs/stanford_${STAGE}.log"
fi

if [[ "$RUN_DBRAIN" == "1" ]]; then
  require "$DBRAIN_ARRAYS"
  for arm in gt noisy mppca drcnet3d restormer3d; do
    require_arm "$DBRAIN_ARRAYS" "$arm"
  done
  require "$DBRAIN_NORM_PARAMS"
  require "$DBRAIN_ARRAYS/drcnet3d/bvals"
  require "$DBRAIN_ARRAYS/drcnet3d/bvecs"

  python -m paper_eval.cascade_mppca \
    --dataset dbrain \
    --dbrain-src "$DBRAIN_ARRAYS" \
    --norm-params "$DBRAIN_NORM_PARAMS" \
    --out-root "$RERUN_OUT" \
    --patch-radius "$PATCH_RADIUS" \
    --stage "$STAGE" \
    2>&1 | tee "$RERUN_OUT/runs/dbrain_${STAGE}.log"
fi

if [[ "$RUN_METRICS" == "1" ]]; then
  python -m paper_eval.cascade_mppca \
    --out-root "$RERUN_OUT" \
    --stage summarize \
    2>&1 | tee "$RERUN_OUT/runs/summarize.log"
fi

echo "Done. Outputs in: $RERUN_OUT"
echo "Summary CSV: $RERUN_OUT/paper_tables/cascade_summary.csv"

ROOT="/Users/francisco/Documents/TechJourney/TechJourney/DWMRI" RUN_STANFORD=1 RUN_DBRAIN=0 PATCH_RADIUS=2 \
  bash experiments/rerun_k16_dl_mppca_cascade.sh