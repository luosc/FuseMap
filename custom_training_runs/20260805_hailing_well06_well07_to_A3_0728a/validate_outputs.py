#!/usr/bin/env python3
"""Validate full FuseMap/NNTransfer outputs and write a durable report."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("FUSEMAP_RUN_CONFIG", HERE / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text())
WORK_ROOT = Path(CONFIG["work_root"])
FULL_ROOT = WORK_ROOT / "full"
TRANSFER_ROOT = WORK_ROOT / "label_transfer" / "full"
REPORT_ROOT = WORK_ROOT / "reports"


def sha256(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def main() -> None:
    integration_manifest_path = REPORT_ROOT / "integration_full.manifest.json"
    metrics_path = TRANSFER_ROOT / "metrics.json"
    integration_manifest = json.loads(integration_manifest_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    if integration_manifest["status"] != "complete":
        raise RuntimeError("Full integration manifest is not complete")

    joint_path = FULL_ROOT / "ad_celltype_embedding.h5ad"
    spatial_path = FULL_ROOT / "ad_tissueregion_embedding.h5ad"
    labeled_path = TRANSFER_ROOT / "A3_0728a_fusemap_labeled.h5ad"
    query_embedding_path = TRANSFER_ROOT / "A3_0728a_fusemap_embedding_and_labels.h5ad"
    labels_csv_path = TRANSFER_ROOT / "A3_0728a_fusemap_labels.csv.gz"
    prepared_a3_path = Path(CONFIG["prepared_a3"])
    prepared_a3_manifest_path = prepared_a3_path.with_name(
        f"{prepared_a3_path.stem}.manifest.json"
    )

    joint = ad.read_h5ad(joint_path, backed="r")
    batches = joint.obs["batch"].astype(str).value_counts().sort_index().to_dict()
    expected_joint = {"sample0": 58117, "sample1": 45268, "sample2": 366281}
    if batches != expected_joint:
        raise RuntimeError(f"Unexpected joint batch counts: {batches} != {expected_joint}")
    if joint.shape != (469666, 64):
        raise RuntimeError(f"Unexpected joint embedding shape: {joint.shape}")

    spatial = None
    if CONFIG.get("require_spatial_outputs", False):
        spatial = ad.read_h5ad(spatial_path, backed="r")
        spatial_batches = spatial.obs["batch"].astype(str).value_counts().sort_index().to_dict()
        if spatial.shape != joint.shape or spatial_batches != batches:
            raise RuntimeError(
                "Spatial and cell embeddings do not have matching shapes and batch counts"
            )

    labeled = ad.read_h5ad(labeled_path)
    if labeled.shape != (372425, 1733):
        raise RuntimeError(f"Unexpected labeled A3 shape: {labeled.shape}")
    status = labeled.obs["fusemap_integration_status"].astype(str)
    integrated = status == "integrated"
    excluded = status == "excluded_by_fusemap_preprocessing"
    if int(integrated.sum()) != 366281 or int(excluded.sum()) != 6144:
        raise RuntimeError("A3 integration-status counts do not match FuseMap output")

    predicted = labeled.obs["fusemap_predicted_main_cell_type"]
    confidence = pd.to_numeric(labeled.obs["fusemap_prediction_confidence"], errors="coerce")
    uncertainty = pd.to_numeric(labeled.obs["fusemap_prediction_uncertainty"], errors="coerce")
    entropy = pd.to_numeric(
        labeled.obs["fusemap_prediction_entropy_normalized"], errors="coerce"
    )
    if int(predicted.notna().sum()) != 366281 or not predicted[excluded].isna().all():
        raise RuntimeError("Prediction missingness is not aligned with integration status")
    for name, values in {
        "confidence": confidence,
        "uncertainty": uncertainty,
        "entropy": entropy,
    }.items():
        if not values[integrated].between(0.0, 1.0).all() or not values[excluded].isna().all():
            raise RuntimeError(f"{name} values are invalid or misaligned")
    if not np.allclose(
        confidence[integrated].to_numpy() + uncertainty[integrated].to_numpy(),
        1.0,
        atol=1e-6,
    ):
        raise RuntimeError("Confidence and uncertainty do not sum to one")

    fusemap_matrix = np.asarray(labeled.obsm["X_fusemap"])
    missing_embedding_rows = np.isnan(fusemap_matrix).all(axis=1)
    partial_missing_rows = np.isnan(fusemap_matrix).any(axis=1) & ~missing_embedding_rows
    if partial_missing_rows.any() or not np.array_equal(missing_embedding_rows, excluded.to_numpy()):
        raise RuntimeError("X_fusemap missing rows are not aligned with preprocessing exclusions")
    if not np.isfinite(fusemap_matrix[integrated]).all():
        raise RuntimeError("Integrated X_fusemap rows contain non-finite values")

    csv = pd.read_csv(labels_csv_path, index_col=0)
    if len(csv) != labeled.n_obs or not np.array_equal(csv.index.astype(str), labeled.obs_names.astype(str)):
        raise RuntimeError("CSV predictions are not row-aligned with labeled A3 H5AD")

    deliverables = [
        labeled_path,
        query_embedding_path,
        labels_csv_path,
        joint_path,
        FULL_ROOT / "ad_gene_embedding.h5ad",
        FULL_ROOT / "trained_model" / "FuseMap_pretrain_model_final.pt",
        FULL_ROOT / "trained_model" / "FuseMap_final_model_final.pt",
        TRANSFER_ROOT / "NNTransfer_Main_molecular_cell_type.pt",
        TRANSFER_ROOT / "label_encoder_classes.json",
        TRANSFER_ROOT / "metrics.json",
        TRANSFER_ROOT / "training_history.csv",
        TRANSFER_ROOT / "heldout_classification_report.csv",
        TRANSFER_ROOT / "heldout_confusion_matrix.csv",
        integration_manifest_path,
        prepared_a3_manifest_path,
    ]
    if spatial is not None:
        deliverables.extend(
            [
                spatial_path,
                FULL_ROOT / "latent_embeddings_all_spatial_pretrain.pkl",
                FULL_ROOT / "latent_embeddings_all_spatial_final.pkl",
                FULL_ROOT / "balance_weight_spatial.pkl",
            ]
        )
    report = {
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "run_id": CONFIG["run_id"],
        "tutorial_url": CONFIG["tutorial_url"],
        "sample_order": CONFIG["sample_order"],
        "joint_embedding_shape": [int(joint.n_obs), int(joint.n_vars)],
        "spatial_embedding_shape": (
            [int(spatial.n_obs), int(spatial.n_vars)] if spatial is not None else None
        ),
        "joint_batch_counts": batches,
        "a3_input_cells": int(labeled.n_obs),
        "a3_integrated_and_predicted_cells": int(integrated.sum()),
        "a3_excluded_by_fusemap_preprocessing": int(excluded.sum()),
        "reference_annotated_training_cells": metrics["n_reference_annotated"],
        "reference_unannotated_excluded_from_classifier": metrics[
            "n_reference_unannotated_excluded"
        ],
        "label_classes": metrics["classes"],
        "heldout_accuracy": metrics["test_accuracy"],
        "heldout_balanced_accuracy": metrics["test_balanced_accuracy"],
        "mean_a3_confidence": metrics["mean_a3_confidence"],
        "median_a3_confidence": metrics["median_a3_confidence"],
        "prediction_counts": metrics["prediction_counts"],
        "deliverables": {path.name: file_record(path) for path in deliverables},
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    validation_path = REPORT_ROOT / "validation.json"
    validation_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    summary = f"""# FuseMap well06/well07 to A3 0728a: completed run

- Workflow: author-approved Tutorial I joint integration, followed by NNTransfer.
- Sample order: `sample0=well06`, `sample1=well07`, `sample2=A3_0728a`.
- Joint embedding: `{joint.n_obs:,} x {joint.n_vars}`.
- Spatial embedding: `{spatial.shape if spatial is not None else 'not required'}`.
- Reference classifier training cells: `{metrics['n_reference_annotated']:,}`; `Unannotated` excluded: `{metrics['n_reference_unannotated_excluded']:,}`.
- A3 input cells: `{labeled.n_obs:,}`.
- A3 integrated and predicted: `{int(integrated.sum()):,}`.
- A3 excluded by FuseMap low-count preprocessing: `{int(excluded.sum()):,}`; retained in the labeled H5AD with status and missing embedding/label.
- NNTransfer held-out accuracy: `{metrics['test_accuracy']:.4f}`.
- NNTransfer held-out balanced accuracy: `{metrics['test_balanced_accuracy']:.4f}`.
- Mean/median A3 confidence: `{metrics['mean_a3_confidence']:.4f}` / `{metrics['median_a3_confidence']:.4f}`.

Primary user-facing files:

- `A3_0728a_fusemap_labeled.h5ad`: complete A3 query with labels, confidence, status, and `obsm['X_fusemap']`.
- `A3_0728a_fusemap_labels.csv.gz`: row-aligned label/confidence/status table.
- `A3_0728a_fusemap_embedding_and_labels.h5ad`: retained A3 FuseMap embedding and labels only.
- `reference_and_query_fusemap_embedding.h5ad`: joint well06/well07/A3 embedding.
- `models/`: FuseMap and NNTransfer model weights.
- `reports/validation.json`: hashes, counts, metrics, and validation evidence.
"""
    (REPORT_ROOT / "FINAL_SUMMARY.md").write_text(summary)
    joint.file.close()
    if spatial is not None:
        spatial.file.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
