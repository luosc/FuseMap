#!/usr/bin/env python3
"""Visualize ranked FuseMap marker genes across transferred cell types."""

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
from scipy import sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", required=True, type=Path)
    parser.add_argument("--marker-workbook", required=True, type=Path)
    parser.add_argument("--sheet-map", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--groupby", default="fusemap_celltype")
    parser.add_argument("--top-markers", default=2, type=int)
    parser.add_argument("--target-sum", default=10_000.0, type=float)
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


def read_top_markers(
    workbook_path: Path,
    sheet_map_path: Path,
    top_markers: int,
) -> tuple[list[str], dict[str, list[dict[str, float | str]]]]:
    sheet_map = pd.read_csv(sheet_map_path)
    required = {"group", "sheet_name"}
    missing = sorted(required - set(sheet_map.columns))
    if missing:
        raise ValueError(f"Sheet map is missing columns: {missing}")

    groups: list[str] = []
    markers: dict[str, list[dict[str, float | str]]] = {}
    workbook = pd.ExcelFile(workbook_path)
    available_sheets = set(workbook.sheet_names)
    for row in sheet_map.itertuples(index=False):
        group = str(row.group)
        sheet_name = str(row.sheet_name)
        if sheet_name not in available_sheets:
            raise ValueError(f"Workbook is missing sheet {sheet_name!r} for {group!r}")
        frame = workbook.parse(sheet_name=sheet_name, index_col=0)
        if "names" not in frame or "scores" not in frame:
            raise ValueError(f"Sheet {sheet_name!r} lacks names or scores columns")
        selected = frame.loc[frame["names"].notna(), ["names", "scores"]].head(
            top_markers
        )
        if selected.empty:
            raise ValueError(f"Sheet {sheet_name!r} has no ranked marker genes")
        groups.append(group)
        markers[group] = [
            {"gene": str(record.names), "score": float(record.scores)}
            for record in selected.itertuples(index=False)
        ]
    return groups, markers


def unique_marker_genes(
    groups: list[str], markers: dict[str, list[dict[str, float | str]]]
) -> list[str]:
    genes: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for record in markers[group]:
            gene = str(record["gene"])
            normalized = gene.upper()
            if normalized not in seen:
                seen.add(normalized)
                genes.append(gene)
    return genes


def normalized_selected_expression(
    data: ad.AnnData,
    genes: list[str],
    target_sum: float,
) -> tuple[np.ndarray, np.ndarray]:
    gene_lookup = {str(name).upper(): index for index, name in enumerate(data.var_names)}
    missing = [gene for gene in genes if gene.upper() not in gene_lookup]
    if missing:
        raise ValueError(f"Marker genes are absent from H5AD: {missing}")
    indices = [gene_lookup[gene.upper()] for gene in genes]

    matrix = data.X
    if sparse.issparse(matrix):
        totals = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
        selected_counts = matrix[:, indices].toarray().astype(np.float64)
    else:
        dense = np.asarray(matrix)
        totals = dense.sum(axis=1, dtype=np.float64)
        selected_counts = dense[:, indices].astype(np.float64)
    if not np.isfinite(selected_counts).all() or np.any(selected_counts < 0):
        raise ValueError("Selected marker counts must be finite and nonnegative")
    if np.any(totals <= 0):
        raise ValueError("Cannot normalize cells with zero total counts")

    normalized = np.log1p(selected_counts * (target_sum / totals)[:, None])
    detected = selected_counts > 0
    return normalized, detected


def summarize_by_group(
    labels: pd.Series,
    groups: list[str],
    normalized: np.ndarray,
    detected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    string_labels = labels.astype(str).to_numpy()
    present_labels = set(string_labels)
    absent_groups = [group for group in groups if group not in present_labels]
    if absent_groups:
        raise ValueError(f"Marker workbook groups are absent from H5AD: {absent_groups}")

    means = np.empty((len(groups), normalized.shape[1]), dtype=np.float64)
    fractions = np.empty_like(means)
    for index, group in enumerate(groups):
        selected = string_labels == group
        means[index] = normalized[selected].mean(axis=0)
        fractions[index] = detected[selected].mean(axis=0)
    return means, fractions


def plot_dotplot(
    groups: list[str],
    genes: list[str],
    means: np.ndarray,
    fractions: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    width = max(14.0, 0.34 * len(genes))
    height = max(9.0, 0.38 * len(groups))
    figure, axis = plt.subplots(figsize=(width, height), dpi=180)
    x_grid, y_grid = np.meshgrid(np.arange(len(genes)), np.arange(len(groups)))
    points = axis.scatter(
        x_grid.ravel(),
        y_grid.ravel(),
        s=8.0 + 180.0 * fractions.ravel(),
        c=means.ravel(),
        cmap="viridis",
        linewidths=0.15,
        edgecolors="#404040",
    )
    axis.set_xticks(np.arange(len(genes)), genes, rotation=90, fontsize=8)
    axis.set_yticks(np.arange(len(groups)), groups, fontsize=8)
    axis.set_xlim(-0.7, len(genes) - 0.3)
    axis.set_ylim(len(groups) - 0.3, -0.7)
    axis.grid(color="#e6e6e6", linewidth=0.5)
    axis.set_title(title)
    figure.colorbar(points, ax=axis, pad=0.01, label="mean log1p normalized expression")
    for fraction in (0.1, 0.5, 1.0):
        axis.scatter([], [], s=8.0 + 180.0 * fraction, color="#808080", label=f"{fraction:.0%}")
    axis.legend(
        title="cells detected",
        bbox_to_anchor=(1.13, 1.0),
        loc="upper left",
        frameon=False,
    )
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_heatmap(
    groups: list[str],
    genes: list[str],
    means: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    standard_deviation = means.std(axis=0)
    standard_deviation[standard_deviation == 0] = 1.0
    scaled = (means - means.mean(axis=0)) / standard_deviation
    width = max(14.0, 0.34 * len(genes))
    height = max(9.0, 0.38 * len(groups))
    figure, axis = plt.subplots(figsize=(width, height), dpi=180)
    image = axis.imshow(
        np.clip(scaled, -2.5, 2.5),
        aspect="auto",
        cmap="coolwarm",
        vmin=-2.5,
        vmax=2.5,
        interpolation="nearest",
    )
    axis.set_xticks(np.arange(len(genes)), genes, rotation=90, fontsize=8)
    axis.set_yticks(np.arange(len(groups)), groups, fontsize=8)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, pad=0.01, label="mean-expression z-score by gene")
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_ranked_scores(
    groups: list[str],
    markers: dict[str, list[dict[str, float | str]]],
    output_path: Path,
    title: str,
) -> None:
    columns = 4
    rows = math.ceil(len(groups) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.8 * columns, 3.0 * rows),
        dpi=180,
    )
    axes = np.asarray(axes).reshape(-1)
    for axis, group in zip(axes, groups):
        records = markers[group]
        genes = [str(record["gene"]) for record in records][::-1]
        scores = [float(record["score"]) for record in records][::-1]
        axis.barh(genes, scores, color="#4c78a8")
        axis.set_title(textwrap.fill(group, width=32), fontsize=9)
        axis.set_xlabel("Wilcoxon score", fontsize=8)
        axis.tick_params(axis="both", labelsize=8)
        axis.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    for axis in axes[len(groups) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    input_h5ad = args.input_h5ad.resolve()
    marker_workbook = args.marker_workbook.resolve()
    sheet_map = args.sheet_map.resolve()
    output_dir = args.output_dir.resolve()
    for path in (input_h5ad, marker_workbook, sheet_map):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.top_markers <= 0:
        raise ValueError("--top-markers must be positive")
    if args.target_sum <= 0:
        raise ValueError("--target-sum must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.run_id}_{args.condition}_fusemap_top{args.top_markers}_markers"
    dotplot_path = output_dir / f"{prefix}_dotplot.png"
    heatmap_path = output_dir / f"{prefix}_heatmap.png"
    scores_path = output_dir / f"{prefix}_wilcoxon_scores.png"
    summary_path = output_dir / f"{prefix}_plot_summary.json"
    output_paths = (dotplot_path, heatmap_path, scores_path, summary_path)
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite: " + ", ".join(str(path) for path in existing)
        )

    groups, markers = read_top_markers(marker_workbook, sheet_map, args.top_markers)
    genes = unique_marker_genes(groups, markers)
    data = ad.read_h5ad(input_h5ad)
    if args.groupby not in data.obs:
        raise KeyError(f"Annotation column {args.groupby!r} is absent from H5AD")
    normalized, detected = normalized_selected_expression(data, genes, args.target_sum)
    means, fractions = summarize_by_group(
        data.obs[args.groupby], groups, normalized, detected
    )
    plotted_groups = groups
    title_prefix = f"{args.run_id}: {args.condition} FuseMap"
    plot_dotplot(
        plotted_groups,
        genes,
        means,
        fractions,
        dotplot_path,
        f"{title_prefix} top filtered marker dot plot",
    )
    plot_heatmap(
        plotted_groups,
        genes,
        means,
        heatmap_path,
        f"{title_prefix} top filtered marker heatmap",
    )
    plot_ranked_scores(
        plotted_groups,
        markers,
        scores_path,
        f"{title_prefix} top filtered marker Wilcoxon scores",
    )

    annotated_groups = set(data.obs[args.groupby].astype(str))
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "condition": args.condition,
        "input_h5ad": str(input_h5ad),
        "marker_workbook": str(marker_workbook),
        "sheet_map": str(sheet_map),
        "groupby": args.groupby,
        "top_markers_per_group": args.top_markers,
        "target_sum": args.target_sum,
        "plotted_groups": plotted_groups,
        "groups_without_marker_sheets": sorted(annotated_groups - set(plotted_groups)),
        "unique_marker_genes": genes,
        "markers_by_group": markers,
        "outputs": {
            "dotplot": {"path": str(dotplot_path), "sha256": sha256(dotplot_path)},
            "heatmap": {"path": str(heatmap_path), "sha256": sha256(heatmap_path)},
            "wilcoxon_scores": {
                "path": str(scores_path),
                "sha256": sha256(scores_path),
            },
        },
    }
    write_json(summary_path, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
