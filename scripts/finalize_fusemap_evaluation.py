#!/usr/bin/env python3
"""Finalize one monolithic FuseMap mapping into comparable evaluation outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad

if "MPLCONFIGDIR" not in os.environ:
    matplotlib_cache = Path(tempfile.gettempdir()) / f"fusemap-matplotlib-{os.getuid()}"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_cache)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABEL_COLUMNS = (
    "fusemap_celltype",
    "fusemap_celltype_score",
    "fusemap_celltype_margin",
    "fusemap_tissueregion",
    "fusemap_tissueregion_score",
    "fusemap_tissueregion_margin",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-input", required=True, type=Path)
    parser.add_argument("--mapping-run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--graph-method", default="delaunay3d")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def plot_three_views(data: ad.AnnData, output: Path, title: str) -> None:
    obs = data.obs
    labels = obs["fusemap_celltype"].astype(str)
    categories = labels.value_counts().index.tolist()
    category_index = {category: index for index, category in enumerate(categories)}
    colors = plt.get_cmap("gist_ncar", len(categories))
    point_colors = np.asarray([colors(category_index[label]) for label in labels])

    x = obs["x"].to_numpy(dtype=float)
    y = obs["y"].to_numpy(dtype=float)
    z = obs["z"].to_numpy(dtype=float)
    figure, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=180)
    views = (
        (axes[0, 0], x, y, "x (um)", "y (um)", "XY view", True),
        (axes[0, 1], x, z, "x (um)", "z (um)", "XZ view", False),
        (axes[1, 0], y, z, "y (um)", "z (um)", "YZ view", False),
    )
    for axis, horizontal, vertical, h_label, v_label, view_title, equal in views:
        axis.scatter(
            horizontal,
            vertical,
            s=1.5,
            c=point_colors,
            alpha=0.65,
            linewidths=0,
            rasterized=True,
        )
        axis.set_xlabel(h_label)
        axis.set_ylabel(v_label)
        axis.set_title(view_title)
        axis.set_aspect("equal" if equal else "auto", adjustable="box")
    axes[0, 0].invert_yaxis()

    counts = labels.value_counts().sort_values(ascending=True)
    bar_colors = [colors(category_index[label]) for label in counts.index]
    axes[1, 1].barh(counts.index, counts.to_numpy(), color=bar_colors)
    axes[1, 1].set_xlabel("cells")
    axes[1, 1].set_title("FuseMap cell-type counts")
    axes[1, 1].tick_params(axis="y", labelsize=7)
    figure.suptitle(title, fontsize=16)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def plot_xy_facets(data: ad.AnnData, output: Path, title: str) -> None:
    obs = data.obs
    labels = obs["fusemap_celltype"].astype(str).to_numpy()
    x = obs["x"].to_numpy(dtype=float)
    y = obs["y"].to_numpy(dtype=float)
    cell_types, counts = np.unique(labels, return_counts=True)
    order = np.argsort(counts)[::-1]
    cell_types = cell_types[order]
    counts = counts[order]

    columns = 5
    rows = math.ceil(len(cell_types) / columns)
    colors = plt.get_cmap("gist_ncar", len(cell_types))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.4 * columns, 3.8 * rows),
        dpi=180,
        sharex=True,
        sharey=True,
    )
    axes = np.asarray(axes).reshape(-1)
    for index, (axis, cell_type, count) in enumerate(
        zip(axes, cell_types, counts)
    ):
        selected = labels == cell_type
        axis.scatter(
            x,
            y,
            s=0.3,
            color="#d9d9d9",
            alpha=0.25,
            linewidths=0,
            rasterized=True,
        )
        axis.scatter(
            x[selected],
            y[selected],
            s=2.0,
            color=colors(index),
            alpha=0.85,
            linewidths=0,
            rasterized=True,
        )
        label = textwrap.fill(str(cell_type), width=34)
        axis.set_title(f"{label}\n{count:,} cells", fontsize=8)
        axis.set_aspect("equal", adjustable="box")
        axis.invert_yaxis()
        axis.set_axis_off()
    for axis in axes[len(cell_types) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    prepared_input = args.prepared_input.resolve()
    mapping_run_dir = args.mapping_run_dir.resolve()
    output_dir = args.output_dir.resolve()
    predictions_input = mapping_run_dir / "artifacts/predictions.csv.gz"
    embedding_input = mapping_run_dir / "output/ad_celltype_embedding.h5ad"
    run_manifest_path = mapping_run_dir / "artifacts/run_manifest.json"
    for path in (
        prepared_input,
        predictions_input,
        embedding_input,
        run_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    prefix = f"{args.run_id}_{args.condition}_fusemap"
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"{prefix}_annotated_raw_counts.h5ad"
    predictions_path = output_dir / f"{prefix}_predictions.csv.gz"
    three_view_path = output_dir / f"{prefix}_celltypes_3view.png"
    facets_path = output_dir / f"{prefix}_celltype_xy_facets.png"
    summary_path = output_dir / "evaluation_summary.json"
    outputs = (
        annotated_path,
        predictions_path,
        three_view_path,
        facets_path,
        summary_path,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite: " + ", ".join(str(path) for path in existing)
        )

    prepared = ad.read_h5ad(prepared_input)
    embedding = ad.read_h5ad(embedding_input)
    predictions = pd.read_csv(predictions_input, index_col="cell_id")
    missing_columns = sorted(set(LABEL_COLUMNS) - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"Predictions are missing columns: {missing_columns}")
    if not prepared.obs_names.equals(embedding.obs_names):
        raise ValueError("Prepared input and FuseMap embedding cell axes differ")
    if not prepared.obs_names.equals(predictions.index):
        raise ValueError("Prepared input and prediction cell axes differ")
    if embedding.n_vars != 64:
        raise ValueError(f"Expected a 64-dimensional embedding, observed {embedding.n_vars}")
    if predictions[list(LABEL_COLUMNS)].isna().any().any():
        raise ValueError("FuseMap labels or scores contain missing values")
    if not np.isfinite(np.asarray(embedding.X)).all():
        raise ValueError("FuseMap embedding contains non-finite values")

    for column in LABEL_COLUMNS:
        prepared.obs[column] = predictions.loc[prepared.obs_names, column].to_numpy()
    prepared.obsm["X_fusemap"] = np.asarray(embedding.X, dtype=np.float32)
    input_provenance = prepared.uns.get("fusemap_evaluation_input", {})
    prepared.uns["fusemap_mapping"] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "condition": args.condition,
        "mapping_run_dir": str(mapping_run_dir),
        "mapping_run_manifest": str(run_manifest_path),
        "graph_method": args.graph_method,
        "adaptation_semantics": "one monolithic adaptation model for all input cells",
    }
    temporary = annotated_path.with_name(
        f".{annotated_path.stem}.tmp{annotated_path.suffix}"
    )
    prepared.write_h5ad(temporary, compression="lzf")
    temporary.replace(annotated_path)

    predictions.to_csv(predictions_path, compression="gzip")
    cell_counts = predictions["fusemap_celltype"].value_counts().sort_values(
        ascending=False
    )
    region_counts = predictions["fusemap_tissueregion"].value_counts().sort_values(
        ascending=False
    )
    cell_counts.rename_axis("fusemap_celltype").rename("count").to_csv(
        output_dir / "celltype_counts.csv"
    )
    region_counts.rename_axis("fusemap_tissueregion").rename("count").to_csv(
        output_dir / "tissueregion_counts.csv"
    )
    if "leiden" in prepared.obs:
        pd.crosstab(
            prepared.obs["leiden"].astype(str),
            prepared.obs["fusemap_celltype"].astype(str),
        ).to_csv(output_dir / "leiden_by_fusemap_celltype.csv")

    plot_three_views(
        prepared,
        three_view_path,
        f"{args.run_id}: {args.condition} FuseMap monolithic molCCF mapping",
    )
    plot_xy_facets(
        prepared,
        facets_path,
        f"{args.run_id}: {args.condition} FuseMap cell types",
    )

    run_manifest = json.loads(run_manifest_path.read_text())
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "run_id": args.run_id,
        "condition": args.condition,
        "source_preprocessing_h5ad": input_provenance.get(
            "source_preprocessing_h5ad"
        ),
        "prepared_input": str(prepared_input),
        "mapping_run_dir": str(mapping_run_dir),
        "graph_method": args.graph_method,
        "adaptation_semantics": "monolithic",
        "cells": int(prepared.n_obs),
        "genes": int(prepared.n_vars),
        "reference_gene_matches": int(run_manifest["reference_gene_matches"]),
        "cell_types_present": int(cell_counts.size),
        "tissue_regions_present": int(region_counts.size),
        "missing_cell_type_labels": int(
            predictions["fusemap_celltype"].isna().sum()
        ),
        "missing_tissue_region_labels": int(
            predictions["fusemap_tissueregion"].isna().sum()
        ),
        "dominant_cell_type": str(cell_counts.index[0]),
        "dominant_cell_type_fraction": float(
            cell_counts.iloc[0] / predictions.shape[0]
        ),
        "celltype_score_quantiles": {
            str(quantile): float(value)
            for quantile, value in predictions["fusemap_celltype_score"]
            .quantile([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0])
            .items()
        },
        "mapping_elapsed_seconds": float(run_manifest["elapsed_seconds"]),
        "peak_gpu_memory_bytes": int(run_manifest["peak_gpu_memory_bytes"]),
        "mapping_manifest": {
            "path": str(run_manifest_path),
            "sha256": sha256(run_manifest_path),
        },
        "outputs": {
            "annotated_h5ad": {
                "path": str(annotated_path),
                "bytes": annotated_path.stat().st_size,
                "sha256": sha256(annotated_path),
            },
            "predictions_csv": {
                "path": str(predictions_path),
                "bytes": predictions_path.stat().st_size,
                "sha256": sha256(predictions_path),
            },
            "three_view_plot": str(three_view_path),
            "xy_celltype_facets": str(facets_path),
        },
    }
    write_json(summary_path, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
