#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-smoke}"
if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "Usage: $0 [smoke|full]" >&2
    exit 2
fi

BASE_RUN_DIR="/software/lsc/code/fusemap/custom_training_runs/20260805_hailing_well06_well07_to_A3_0728a"
RUN_DIR="/software/lsc/code/fusemap/custom_training_runs/20260809_hailing_well06_well07_to_A3_0728a_spatial_tutorial1"
PYTHON="/software/lsc/fusemap-env/bin/python"
WORK_ROOT="/data1/projectome/fusemap/20260809_hailing_well06_well07_to_A3_0728a_spatial_tutorial1"

export FUSEMAP_RUN_CONFIG="$RUN_DIR/config.json"
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="/tmp/fusemap_20260809_spatial_numba_cache"
export MPLCONFIGDIR="/tmp/fusemap_20260809_spatial_mpl_cache"
# Upstream FuseMap is single-GPU. Allow callers to select the device while
# defaulting to GPU 0; listing more devices does not parallelize training.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$WORK_ROOT/logs"

"$PYTHON" "$BASE_RUN_DIR/run_joint_integration.py" --check-only \
    2>&1 | tee "$WORK_ROOT/logs/spatial_branch_check.log"
"$PYTHON" "$BASE_RUN_DIR/run_joint_integration.py" --mode "$MODE" \
    2>&1 | tee "$WORK_ROOT/logs/integration_${MODE}.log"
"$PYTHON" "$BASE_RUN_DIR/transfer_labels.py" --mode "$MODE" \
    2>&1 | tee "$WORK_ROOT/logs/label_transfer_${MODE}.log"

if [[ "$MODE" == "full" ]]; then
    "$PYTHON" "$BASE_RUN_DIR/validate_outputs.py" \
        2>&1 | tee "$WORK_ROOT/logs/validation_full.log"
fi
