#!/usr/bin/env python3
"""Compare two FuseMap evaluation outputs on their exact shared cell IDs.

The reported agreements are pipeline concordance metrics, not biological
accuracy, unless an independently validated ground-truth label is supplied by a
separate analysis.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    cohen_kappa_score,
    normalized_mutual_info_score,
)


LABEL_COLUMNS = (
    "fusemap_celltype",
    "fusemap_celltype_score",
    "fusemap_tissueregion",
    "fusemap_tissueregion_score",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    parser.add_argument("--left-id", required=True)
    parser.add_argument("--right-id", required=True)
    parser.add_argument("--left-design", default="")
    parser.add_argument("--right-design", default="")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def label_metrics(left: pd.Series, right: pd.Series) -> dict[str, float]:
    left_values = left.astype(str).to_numpy()
    right_values = right.astype(str).to_numpy()
    return {
        "exact_agreement": float(np.mean(left_values == right_values)),
        "cohen_kappa": float(cohen_kappa_score(left_values, right_values)),
        "adjusted_rand_index": float(adjusted_rand_score(left_values, right_values)),
        "normalized_mutual_information": float(
            normalized_mutual_info_score(left_values, right_values)
        ),
    }


def main() -> int:
    args = parse_args()
    left_path = args.left.resolve()
    right_path = args.right.resolve()
    output_dir = args.output_dir.resolve()
    for path in (left_path, right_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "summary": output_dir / "comparison_summary.json",
        "report": output_dir / "README.md",
        "matched_cells": output_dir / "matched_cell_predictions.csv.gz",
        "celltype_confusion": output_dir / "celltype_confusion_counts.csv",
        "celltype_confusion_row_fraction": output_dir
        / "celltype_confusion_row_fraction.csv",
        "tissueregion_confusion": output_dir / "tissueregion_confusion_counts.csv",
        "celltype_agreement_by_left_label": output_dir
        / "celltype_agreement_by_left_label.csv",
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite: " + ", ".join(str(path) for path in existing)
        )

    left = ad.read_h5ad(left_path, backed="r")
    right = ad.read_h5ad(right_path, backed="r")
    try:
        if left.obs_names.has_duplicates or right.obs_names.has_duplicates:
            raise ValueError("Both evaluation H5ADs must have unique cell IDs")
        for run_id, data in ((args.left_id, left), (args.right_id, right)):
            missing = sorted(set(LABEL_COLUMNS) - set(data.obs.columns))
            if missing:
                raise ValueError(f"{run_id} is missing obs columns: {missing}")

        overlap = left.obs_names.intersection(right.obs_names, sort=False)
        if overlap.empty:
            raise ValueError("The evaluation H5ADs have no shared cell IDs")
        left_obs = left.obs.loc[overlap, list(LABEL_COLUMNS)].copy()
        right_obs = right.obs.loc[overlap, list(LABEL_COLUMNS)].copy()
        if left_obs.isna().any().any() or right_obs.isna().any().any():
            raise ValueError("Matched FuseMap labels or scores contain missing values")

        matched = pd.DataFrame(index=overlap)
        matched.index.name = "cell_id"
        for column in LABEL_COLUMNS:
            matched[f"{args.left_id}_{column}"] = left_obs[column].to_numpy()
            matched[f"{args.right_id}_{column}"] = right_obs[column].to_numpy()
        matched["celltype_agrees"] = (
            left_obs["fusemap_celltype"].astype(str).to_numpy()
            == right_obs["fusemap_celltype"].astype(str).to_numpy()
        )
        matched["tissueregion_agrees"] = (
            left_obs["fusemap_tissueregion"].astype(str).to_numpy()
            == right_obs["fusemap_tissueregion"].astype(str).to_numpy()
        )
        matched.to_csv(output_paths["matched_cells"], compression="gzip")

        celltype_confusion = pd.crosstab(
            left_obs["fusemap_celltype"].astype(str),
            right_obs["fusemap_celltype"].astype(str),
        )
        celltype_confusion.index.name = f"{args.left_id}_fusemap_celltype"
        celltype_confusion.columns.name = f"{args.right_id}_fusemap_celltype"
        celltype_confusion.to_csv(output_paths["celltype_confusion"])
        celltype_confusion.div(celltype_confusion.sum(axis=1), axis=0).to_csv(
            output_paths["celltype_confusion_row_fraction"]
        )

        region_confusion = pd.crosstab(
            left_obs["fusemap_tissueregion"].astype(str),
            right_obs["fusemap_tissueregion"].astype(str),
        )
        region_confusion.index.name = f"{args.left_id}_fusemap_tissueregion"
        region_confusion.columns.name = f"{args.right_id}_fusemap_tissueregion"
        region_confusion.to_csv(output_paths["tissueregion_confusion"])

        agreement_by_label = (
            matched.assign(
                left_celltype=left_obs["fusemap_celltype"].astype(str).to_numpy()
            )
            .groupby("left_celltype", observed=True)["celltype_agrees"]
            .agg(["size", "sum", "mean"])
            .rename(
                columns={
                    "size": "matched_cells",
                    "sum": "agreeing_cells",
                    "mean": "agreement_fraction",
                }
            )
            .sort_values("matched_cells", ascending=False)
        )
        agreement_by_label.index.name = f"{args.left_id}_fusemap_celltype"
        agreement_by_label.to_csv(output_paths["celltype_agreement_by_left_label"])

        celltype_metrics = label_metrics(
            left_obs["fusemap_celltype"], right_obs["fusemap_celltype"]
        )
        region_metrics = label_metrics(
            left_obs["fusemap_tissueregion"],
            right_obs["fusemap_tissueregion"],
        )
        summary = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "interpretation": "matched_cell_pipeline_concordance_not_ground_truth_accuracy",
            "left": {
                "run_id": args.left_id,
                "path": str(left_path),
                "design": args.left_design or None,
                "cells": int(left.n_obs),
                "genes": int(left.n_vars),
                "matched_fraction": float(len(overlap) / left.n_obs),
            },
            "right": {
                "run_id": args.right_id,
                "path": str(right_path),
                "design": args.right_design or None,
                "cells": int(right.n_obs),
                "genes": int(right.n_vars),
                "matched_fraction": float(len(overlap) / right.n_obs),
            },
            "matched_cells": int(len(overlap)),
            "celltype": celltype_metrics,
            "tissueregion": region_metrics,
            "score_medians": {
                args.left_id: {
                    "celltype": float(left_obs["fusemap_celltype_score"].median()),
                    "tissueregion": float(
                        left_obs["fusemap_tissueregion_score"].median()
                    ),
                },
                args.right_id: {
                    "celltype": float(right_obs["fusemap_celltype_score"].median()),
                    "tissueregion": float(
                        right_obs["fusemap_tissueregion_score"].median()
                    ),
                },
            },
            "outputs": {name: str(path) for name, path in output_paths.items()},
        }
        write_json(output_paths["summary"], summary)

        design_lines = []
        if args.left_design:
            design_lines.append(f"- {args.left_id} design: {args.left_design}")
        if args.right_design:
            design_lines.append(f"- {args.right_id} design: {args.right_design}")
        design_note = "\n".join(design_lines)
        if design_note:
            design_note = f"\nMapping design metadata:\n\n{design_note}\n"

        report = f"""# FuseMap matched-cell comparison: {args.left_id} vs {args.right_id}

This comparison uses exact shared cell IDs. It measures end-to-end pipeline
concordance and is not biological ground-truth accuracy.

- Matched cells: `{len(overlap):,}`
- {args.left_id} matched fraction: `{len(overlap) / left.n_obs:.2%}`
- {args.right_id} matched fraction: `{len(overlap) / right.n_obs:.2%}`
- Cell-type exact agreement: `{celltype_metrics['exact_agreement']:.2%}`
- Cell-type adjusted Rand index: `{celltype_metrics['adjusted_rand_index']:.4f}`
- Cell-type normalized mutual information: `{celltype_metrics['normalized_mutual_information']:.4f}`
- Tissue-region exact agreement: `{region_metrics['exact_agreement']:.2%}`
- Tissue-region adjusted Rand index: `{region_metrics['adjusted_rand_index']:.4f}`
{design_note}
Use the confusion and per-left-label tables to localize disagreement. Differences
in preprocessing, gene axes, cell selection, or mapping design can all affect
these metrics; do not interpret raw agreement as accuracy.
"""
        output_paths["report"].write_text(report)
    finally:
        left.file.close()
        right.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
