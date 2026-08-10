#!/usr/bin/env python3
"""Plot A3 spatial positions and FuseMap UMAP colored by transferred cell type."""

from __future__ import annotations

import argparse
import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/fusemap_20260809_plot_numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fusemap_20260809_plot_mpl_cache")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from matplotlib.lines import Line2D
from PIL import Image


LABEL_KEY = "fusemap_predicted_main_cell_type"
STATUS_KEY = "fusemap_integration_status"
SEED = 0
UMAP_TARGET_CELLS = 60_000


def stratified_indices(labels: np.ndarray, target: int, seed: int) -> np.ndarray:
    """Proportionally sample cells while retaining at least 200 per class."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    selected: list[np.ndarray] = []
    for cell_type, count in zip(classes, counts):
        candidates = np.flatnonzero(labels == cell_type)
        proportional = int(round(target * count / len(labels)))
        take = min(count, max(200, proportional))
        selected.append(rng.choice(candidates, size=take, replace=False))
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices


def make_palette(classes: list[str]) -> dict[str, tuple[float, float, float]]:
    colors = sns.husl_palette(n_colors=len(classes), s=0.82, l=0.53)
    return dict(zip(classes, colors))


def scatter_by_class(
    axis,
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    palette: dict,
    size: float,
    alpha: float,
) -> None:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(labels))
    x, y, labels = x[order], y[order], labels[order]
    for cell_type in classes:
        mask = labels == cell_type
        axis.scatter(
            x[mask],
            y[mask],
            s=size,
            c=[palette[cell_type]],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )


def write_inline_html(image_path: Path, html_path: Path) -> None:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    fragment = f"""<div id="a3-fusemap-spatial-umap" style="width:100%; color:var(--foreground);">
  <img src="data:image/webp;base64,{encoded}" alt="A3 FuseMap spatial map and UMAP colored by transferred main cell type" style="display:block; width:100%; height:auto;" />
</div>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(fragment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--html-output", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = ad.read_h5ad(args.input, backed="r")
    status = data.obs[STATUS_KEY].astype(str).to_numpy()
    labels_all = data.obs[LABEL_KEY].astype(str).to_numpy()
    integrated = status == "integrated"
    integrated_indices = np.flatnonzero(integrated)
    labels = labels_all[integrated]
    classes = sorted(np.unique(labels).tolist())
    palette = make_palette(classes)

    sample_relative = stratified_indices(labels, UMAP_TARGET_CELLS, SEED)
    sample_indices = integrated_indices[sample_relative]
    embedding = np.asarray(data.obsm["X_fusemap"][sample_indices], dtype=np.float32)
    reducer = umap.UMAP(
        n_neighbors=50,
        n_components=2,
        metric="euclidean",
        min_dist=0.5,
        random_state=SEED,
        low_memory=True,
    )
    umap_coordinates = reducer.fit_transform(embedding)

    spatial = np.asarray(data.obsm["spatial"])
    sns.set_theme(style="ticks", context="notebook")
    figure, axes = plt.subplots(1, 2, figsize=(18, 9), constrained_layout=False)

    excluded = ~integrated
    axes[0].scatter(
        spatial[excluded, 0],
        spatial[excluded, 1],
        s=0.25,
        c="#c8c8c8",
        alpha=0.35,
        linewidths=0,
        rasterized=True,
    )
    scatter_by_class(
        axes[0],
        spatial[integrated, 0],
        spatial[integrated, 1],
        labels,
        classes,
        palette,
        size=0.45,
        alpha=0.72,
    )
    axes[0].invert_yaxis()
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title("A3 spatial map — transferred main cell types", fontsize=15)
    axes[0].set_xlabel("global x (pixels)")
    axes[0].set_ylabel("global y (pixels; image axis inverted)")

    sample_labels = labels[sample_relative]
    scatter_by_class(
        axes[1],
        umap_coordinates[:, 0],
        umap_coordinates[:, 1],
        sample_labels,
        classes,
        palette,
        size=2.2,
        alpha=0.72,
    )
    axes[1].set_title(
        f"FuseMap cell-embedding UMAP — {len(sample_indices):,}-cell stratified sample",
        fontsize=15,
    )
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].set_aspect("equal", adjustable="datalim")

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=palette[cell_type],
            markeredgecolor="none",
            markersize=6,
            label=cell_type,
        )
        for cell_type in classes
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor="#c8c8c8",
            markeredgecolor="none",
            markersize=6,
            label="Excluded by FuseMap preprocessing (spatial map only)",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
        handletextpad=0.4,
        columnspacing=1.2,
    )
    figure.suptitle(
        "A3 0728a — spatial-enabled FuseMap label transfer",
        fontsize=18,
        y=0.985,
    )
    figure.text(
        0.5,
        0.945,
        "Spatial panel: all 372,425 cells  •  UMAP: n_neighbors=50, min_dist=0.5, seed=0",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    figure.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.25, wspace=0.16)

    combined_png = args.output_dir / "A3_0728a_fusemap_celltype_spatial_umap.png"
    figure.savefig(combined_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    inline_webp = args.output_dir / "A3_0728a_fusemap_celltype_spatial_umap_inline.webp"
    with Image.open(combined_png) as image:
        image.thumbnail((1800, 1100), Image.Resampling.LANCZOS)
        image.save(inline_webp, format="WEBP", quality=78, method=6)

    sample_table = pd.DataFrame(
        {
            "source_obs_name": data.obs.iloc[sample_indices]["source_obs_name"].astype(str),
            LABEL_KEY: sample_labels,
            "umap_1": umap_coordinates[:, 0],
            "umap_2": umap_coordinates[:, 1],
        }
    )
    sample_table.to_csv(
        args.output_dir / "A3_0728a_fusemap_celltype_umap_sample.csv.gz",
        index=False,
        compression="gzip",
    )
    palette_json = {
        cell_type: "#%02x%02x%02x" % tuple(round(channel * 255) for channel in color)
        for cell_type, color in palette.items()
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "label_key": LABEL_KEY,
        "spatial_coordinates": "obsm['spatial'] == obs[['global_x', 'global_y']]",
        "spatial_cells": int(data.n_obs),
        "integrated_cells": int(integrated.sum()),
        "excluded_cells": int(excluded.sum()),
        "umap_sample_cells": int(len(sample_indices)),
        "umap_parameters": {
            "n_neighbors": 50,
            "min_dist": 0.5,
            "metric": "euclidean",
            "random_state": SEED,
        },
        "palette": palette_json,
        "outputs": [str(combined_png), str(inline_webp)],
    }
    (args.output_dir / "A3_0728a_fusemap_celltype_spatial_umap.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    write_inline_html(inline_webp, args.html_output)
    data.file.close()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
