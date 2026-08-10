#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="/software/lsc/code/fusemap/custom_training_runs/20260805_hailing_well06_well07_to_A3_0728a"
WORK_ROOT="/data1/projectome/fusemap/20260805_hailing_well06_well07_to_A3_0728a_tutorial1"
STAGE_ROOT="$WORK_ROOT/delivery_staging"
FULL_ROOT="$WORK_ROOT/full"
TRANSFER_ROOT="$WORK_ROOT/label_transfer/full"
REPORT_ROOT="$WORK_ROOT/reports"

mkdir -p "$STAGE_ROOT/models" "$STAGE_ROOT/reports" "$STAGE_ROOT/code"

ln -f "$TRANSFER_ROOT/A3_0728a_fusemap_labeled.h5ad" "$STAGE_ROOT/A3_0728a_fusemap_labeled.h5ad"
ln -f "$TRANSFER_ROOT/A3_0728a_fusemap_embedding_and_labels.h5ad" "$STAGE_ROOT/A3_0728a_fusemap_embedding_and_labels.h5ad"
ln -f "$TRANSFER_ROOT/A3_0728a_fusemap_labels.csv.gz" "$STAGE_ROOT/A3_0728a_fusemap_labels.csv.gz"
ln -f "$FULL_ROOT/ad_celltype_embedding.h5ad" "$STAGE_ROOT/reference_and_query_fusemap_embedding.h5ad"
ln -f "$FULL_ROOT/ad_gene_embedding.h5ad" "$STAGE_ROOT/ad_gene_embedding.h5ad"

ln -f "$FULL_ROOT/trained_model/FuseMap_pretrain_model_final.pt" "$STAGE_ROOT/models/FuseMap_pretrain_model_final.pt"
ln -f "$FULL_ROOT/trained_model/FuseMap_final_model_final.pt" "$STAGE_ROOT/models/FuseMap_final_model_final.pt"
ln -f "$TRANSFER_ROOT/NNTransfer_Main_molecular_cell_type.pt" "$STAGE_ROOT/models/NNTransfer_Main_molecular_cell_type.pt"
cp -f "$TRANSFER_ROOT/label_encoder_classes.json" "$STAGE_ROOT/models/label_encoder_classes.json"

cp -f "$REPORT_ROOT/FINAL_SUMMARY.md" "$STAGE_ROOT/README.md"
cp -f "$REPORT_ROOT/validation.json" "$STAGE_ROOT/reports/validation.json"
cp -f "$REPORT_ROOT/integration_full.manifest.json" "$STAGE_ROOT/reports/integration_full.manifest.json"
cp -f "$REPORT_ROOT/integration_smoke.manifest.json" "$STAGE_ROOT/reports/integration_smoke.manifest.json"
cp -f "$WORK_ROOT/inputs/A3_0728a_fusemap_query.manifest.json" "$STAGE_ROOT/reports/A3_0728a_fusemap_query.manifest.json"
cp -f "$TRANSFER_ROOT/metrics.json" "$STAGE_ROOT/reports/NNTransfer_metrics.json"
cp -f "$TRANSFER_ROOT/training_history.csv" "$STAGE_ROOT/reports/NNTransfer_training_history.csv"
cp -f "$TRANSFER_ROOT/heldout_classification_report.csv" "$STAGE_ROOT/reports/NNTransfer_heldout_classification_report.csv"
cp -f "$TRANSFER_ROOT/heldout_confusion_matrix.csv" "$STAGE_ROOT/reports/NNTransfer_heldout_confusion_matrix.csv"
cp -f "$FULL_ROOT/output.log" "$STAGE_ROOT/reports/FuseMap_output.log"

cp -f "$RUN_DIR/config.json" "$STAGE_ROOT/code/config.json"
cp -f "$RUN_DIR/README.md" "$STAGE_ROOT/code/README.md"
cp -f "$RUN_DIR/prepare_a3_query.py" "$STAGE_ROOT/code/prepare_a3_query.py"
cp -f "$RUN_DIR/run_joint_integration.py" "$STAGE_ROOT/code/run_joint_integration.py"
cp -f "$RUN_DIR/transfer_labels.py" "$STAGE_ROOT/code/transfer_labels.py"
cp -f "$RUN_DIR/validate_outputs.py" "$STAGE_ROOT/code/validate_outputs.py"
cp -f "$RUN_DIR/run_pipeline.sh" "$STAGE_ROOT/code/run_pipeline.sh"
cp -f "$RUN_DIR/stage_delivery.sh" "$STAGE_ROOT/code/stage_delivery.sh"

(
    cd "$STAGE_ROOT"
    find . -type f ! -name DELIVERY_SHA256SUMS.txt -print0 \
        | sort -z \
        | xargs -0 sha256sum > DELIVERY_SHA256SUMS.txt
)

echo "$STAGE_ROOT"
