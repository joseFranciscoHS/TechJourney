#!/usr/bin/env bash
# Tier 0b part B on Lightning, one stage per call:
#   STAGE=preflight|smoke|infer|retrain|seeds|post bash experiments/tier0b_lightning.sh
# GPU studio for preflight/smoke/infer/retrain; switch the same studio to CPU for post.
set -euo pipefail

ROOT="${ROOT:-/teamspace/studios/this_studio/TechJourney/DWMRI}"
cd "$ROOT"
source .venv/bin/activate

STAGE="${STAGE:?set STAGE=preflight|smoke|infer|retrain|seeds|post}"
OUT="${OUT:-tmp/tier0b}"
ROWS="${ROWS:-}"
mkdir -p "$OUT"

run_wave() {
  local wave="$1"
  shift
  local -a rows_flag=()
  if [[ -n "$ROWS" ]]; then
    rows_flag=(--rows "$ROWS")
  fi
  python -m paper_eval.tier0b_batch --wave "$wave" --data-root . --out-root "$OUT/$wave" \
    "${rows_flag[@]}"
  python experiments/driver.py --manifest "$OUT/$wave/driver_manifest.yaml" \
    --exp-id "tier0b_$wave" --output-root "$OUT/$wave" \
    --registry-path "$OUT/$wave/registry.jsonl" --resume "$@"
}

require_cuda() {
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "ERROR: STAGE=$STAGE needs a GPU studio" >&2; exit 1; }
}

case "$STAGE" in
  preflight)
    require_cuda
    nvidia-smi --query-gpu=name,memory.total --format=csv
    if [[ ! -e dbrain ]]; then
      ln -s /teamspace/s3_folders/dwmri-dataset dbrain
    fi
    find /teamspace/studios -path '*mds2s*' -name best_loss_checkpoint.pth 2>/dev/null || true
    python -m pytest -q tests/test_supervised_targets.py tests/test_inference_passes.py \
      tests/test_tier0b_batch.py tests/test_run_paths.py
    python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root "$OUT/infer" \
      --dry-run --require-checkpoints > "$OUT/preflight_infer.txt"
    tail -n 40 "$OUT/preflight_infer.txt"
    ;;
  smoke)
    require_cuda
    run_wave smoke --fail-fast
    ;;
  infer)
    require_cuda
    run_wave infer --retry-failed
    ;;
  retrain)
    require_cuda
    run_wave retrain --retry-failed
    ;;
  seeds)
    require_cuda
    run_wave seeds --retry-failed
    python -m paper_eval.tier0b_gates --stage seeds --root . --out "$OUT"
    ;;
  post)
    python -m paper_eval.tier0b_batch --wave promote --data-root . --out-root "$OUT" \
      --promote-from "$OUT/infer" --promote-from "$OUT/retrain"
    dti_rows="$(cat "$OUT/promoted_rows.txt")"
    img_rows="$(cat "$OUT/promoted_image_rows.txt")"
    if [[ -n "$dti_rows" ]]; then
      python -m paper_eval.dbrain_dti_rows --root . \
        --inventory "$OUT/dbrain_dti_rows.batch.yaml" --out-dir "$OUT/dti_v2" --rows "$dti_rows"
    fi
    if [[ -n "$img_rows" ]]; then
      python -m paper_eval.dbrain_image_rows --root . \
        --inventory "$OUT/dbrain_image_rows.batch.yaml" --out-dir "$OUT/image_v2" --rows "$img_rows"
    fi
    python -m paper_eval.sequential_edge_report --root . --arrays-root "$OUT/infer/arrays" \
      --k 16 --out "$OUT/edge_report.json"
    for wave in infer retrain; do
      if [[ -f "$OUT/$wave/registry.jsonl" ]]; then
        python experiments/collect_paper_artifacts.py \
          --output-root "$OUT/$wave" --registry "$OUT/$wave/registry.jsonl" \
          --out-dir "$OUT/$wave/paper_tables"
      fi
    done
    tar czf "$OUT/tier0b_results.tgz" \
      --exclude='arrays' \
      --exclude='tier0b_results.tgz' \
      --exclude='rows/*/*/images' \
      -C "$(dirname "$OUT")" "$(basename "$OUT")"
    ;;
  *)
    echo "Unknown STAGE=$STAGE" >&2
    exit 1
    ;;
esac
