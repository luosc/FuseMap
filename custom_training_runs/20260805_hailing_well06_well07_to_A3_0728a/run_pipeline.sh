#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="/software/lsc/code/fusemap/custom_training_runs/20260805_hailing_well06_well07_to_A3_0728a"
PYTHON="/software/lsc/fusemap-env/bin/python"
WORK_ROOT="/data1/projectome/fusemap/20260805_hailing_well06_well07_to_A3_0728a_tutorial1"

export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="/tmp/fusemap_20260805_numba_cache"
export MPLCONFIGDIR="/tmp/fusemap_20260805_mpl_cache"
export CUDA_VISIBLE_DEVICES="0,1,2,3"

mkdir -p "$WORK_ROOT/logs"

"$PYTHON" "$RUN_DIR/prepare_a3_query.py" 2>&1 | tee "$WORK_ROOT/logs/prepare_a3_query.log"
"$PYTHON" "$RUN_DIR/run_joint_integration.py" --mode smoke 2>&1 | tee "$WORK_ROOT/logs/integration_smoke.log"
"$PYTHON" "$RUN_DIR/transfer_labels.py" --mode smoke 2>&1 | tee "$WORK_ROOT/logs/label_transfer_smoke.log"
"$PYTHON" "$RUN_DIR/run_joint_integration.py" --mode full 2>&1 | tee "$WORK_ROOT/logs/integration_full.log"
"$PYTHON" "$RUN_DIR/transfer_labels.py" --mode full 2>&1 | tee "$WORK_ROOT/logs/label_transfer_full.log"
