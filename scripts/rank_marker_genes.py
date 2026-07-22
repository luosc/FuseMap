#!/usr/bin/env python3
"""Rank marker genes for annotated cells and export notebook-style XLSX files.

The preprocessing and marker-ranking defaults match Projectome cell typing v1:
normalize every cell to 10,000 counts, apply ``log1p``, run a Wilcoxon
``rank_genes_groups`` test against the remaining cells, and filter markers by
in-group and out-group detection fractions.

Example:
    python scripts/rank_marker_genes.py annotated.h5ad markers.xlsx \
        --groupby fusemap_celltype --backend auto

The command writes ``markers.xlsx``, ``markers_filtered.xlsx``, a CSV mapping
Excel-safe worksheet names to complete annotation labels, and a JSON summary.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


LOG_NORMALIZED_LAYER = "log1p_norm1e4"
RANKING_KEY = "rank_genes_groups"
FILTERED_RANKING_KEY = "rank_genes_groups_filtered"
EXCEL_SHEET_NAME_LIMIT = 31
INVALID_EXCEL_SHEET_CHARACTERS = frozenset("[]:*?/\\")


@dataclass(frozen=True)
class SheetRecord:
    """Mapping between an annotation label and its Excel worksheet."""

    group: str
    sheet_name: str
    cells: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_h5ad", type=Path, help="H5AD containing raw counts and annotations")
    parser.add_argument("output_xlsx", type=Path, help="Unfiltered marker workbook")
    parser.add_argument(
        "--groupby",
        default="fusemap_celltype",
        help="obs column containing annotation labels (default: %(default)s)",
    )
    parser.add_argument(
        "--input-layer",
        default=None,
        help="Raw-count layer to use instead of X",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "scanpy", "rapids"),
        default="auto",
        help="Ranking backend; auto uses RAPIDS when available (default: %(default)s)",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device for RAPIDS")
    parser.add_argument("--target-sum", type=float, default=10_000.0)
    parser.add_argument("--min-in-group-fraction", type=float, default=0.1)
    parser.add_argument("--max-out-group-fraction", type=float, default=0.9)
    parser.add_argument(
        "--small-group-policy",
        choices=("error", "exclude"),
        default="error",
        help=(
            "How to handle annotation groups with fewer than two cells; "
            "exclude removes them from marker ranking only (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--allow-noninteger",
        action="store_true",
        help="Allow noninteger nonnegative expression values as normalization input",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing marker outputs",
    )
    return parser


def derived_output_paths(output_xlsx: Path) -> tuple[Path, Path, Path]:
    if output_xlsx.suffix.lower() != ".xlsx":
        raise ValueError(f"Output must end in .xlsx: {output_xlsx}")
    filtered = output_xlsx.with_name(f"{output_xlsx.stem}_filtered.xlsx")
    sheet_map = output_xlsx.with_name(f"{output_xlsx.stem}_sheet_names.csv")
    summary = output_xlsx.with_name(f"{output_xlsx.stem}_summary.json")
    return filtered, sheet_map, summary


def validate_parameters(args: argparse.Namespace) -> None:
    if not args.input_h5ad.is_file():
        raise FileNotFoundError(args.input_h5ad)
    if args.target_sum <= 0:
        raise ValueError("--target-sum must be positive")
    for name in ("min_in_group_fraction", "max_out_group_fraction"):
        value = getattr(args, name)
        if not 0 <= value <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.device < 0:
        raise ValueError("--device must be nonnegative")


def ensure_outputs_available(paths: Sequence[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Output already exists; use --overwrite to replace it: {joined}")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def select_expression_matrix(adata: ad.AnnData, input_layer: str | None) -> None:
    if input_layer is None:
        return
    if input_layer not in adata.layers:
        raise KeyError(f"Input layer {input_layer!r} is not present")
    adata.X = adata.layers[input_layer].copy()


def validate_expression_matrix(adata: ad.AnnData, allow_noninteger: bool) -> None:
    matrix = adata.X
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError(f"Expression matrix must be numeric, received {matrix.dtype}")

    if sparse.issparse(matrix):
        values = matrix.data
        if not np.isfinite(values).all():
            raise ValueError("Expression matrix contains non-finite values")
        if values.size and values.min() < 0:
            raise ValueError("Expression matrix contains negative values")
        if not allow_noninteger and values.size and not np.allclose(values, np.rint(values)):
            raise ValueError("Expression matrix contains noninteger values; pass --allow-noninteger to proceed")
        totals = np.asarray(matrix.sum(axis=1)).ravel()
    else:
        totals = np.empty(adata.n_obs, dtype=np.float64)
        chunk_size = 4096
        for start in range(0, adata.n_obs, chunk_size):
            stop = min(start + chunk_size, adata.n_obs)
            block = np.asarray(matrix[start:stop])
            if not np.isfinite(block).all():
                raise ValueError("Expression matrix contains non-finite values")
            if block.size and block.min() < 0:
                raise ValueError("Expression matrix contains negative values")
            if not allow_noninteger and not np.allclose(block, np.rint(block)):
                raise ValueError(
                    "Expression matrix contains noninteger values; pass --allow-noninteger to proceed"
                )
            totals[start:stop] = block.sum(axis=1, dtype=np.float64)

    zero_count_cells = int(np.count_nonzero(totals <= 0))
    if zero_count_cells:
        raise ValueError(f"Expression matrix contains {zero_count_cells} cells with zero total counts")


def categorical_groups(adata: ad.AnnData, groupby: str) -> tuple[list[str], dict[str, int]]:
    if groupby not in adata.obs:
        raise KeyError(f"Annotation column {groupby!r} is not present in adata.obs")
    labels = adata.obs[groupby]
    if labels.isna().any():
        raise ValueError(f"Annotation column {groupby!r} contains {int(labels.isna().sum())} missing values")

    string_labels = labels.astype(str)
    if isinstance(labels.dtype, pd.CategoricalDtype):
        present = set(string_labels)
        groups = [str(group) for group in labels.cat.categories if str(group) in present]
    else:
        groups = sorted(pd.unique(string_labels).tolist())

    if len(groups) < 2:
        raise ValueError(f"Annotation column {groupby!r} must contain at least two groups")
    counts = string_labels.value_counts().to_dict()
    too_small = {group: counts[group] for group in groups if counts[group] < 2}
    if too_small:
        raise ValueError(f"Each annotation group needs at least two cells; received {too_small}")

    adata.obs[groupby] = pd.Categorical(string_labels, categories=groups)
    return groups, {group: int(counts[group]) for group in groups}


def apply_small_group_policy(
    adata: ad.AnnData,
    groupby: str,
    policy: str,
) -> tuple[ad.AnnData, dict[str, int]]:
    if groupby not in adata.obs:
        raise KeyError(f"Annotation column {groupby!r} is not present in adata.obs")
    labels = adata.obs[groupby]
    if labels.isna().any():
        raise ValueError(
            f"Annotation column {groupby!r} contains {int(labels.isna().sum())} missing values"
        )
    string_labels = labels.astype(str)
    counts = string_labels.value_counts()
    too_small = {
        str(group): int(count)
        for group, count in counts.items()
        if int(count) < 2
    }
    if not too_small:
        return adata, {}
    if policy == "error":
        raise ValueError(
            f"Each annotation group needs at least two cells; received {too_small}"
        )
    selected = ~string_labels.isin(too_small)
    filtered = adata[selected.to_numpy(), :].copy()
    return filtered, too_small


def build_sheet_records(groups: Sequence[str], counts: dict[str, int]) -> list[SheetRecord]:
    width = max(2, len(str(len(groups))))
    records: list[SheetRecord] = []
    for index, group in enumerate(groups, start=1):
        safe_group = "".join(
            "_" if character in INVALID_EXCEL_SHEET_CHARACTERS else character
            for character in group
        ).strip().strip("'")
        if not safe_group:
            safe_group = "group"
        prefix = f"{index:0{width}d}_"
        sheet_name = f"{prefix}{safe_group}"[:EXCEL_SHEET_NAME_LIMIT].rstrip("'")
        records.append(SheetRecord(group=group, sheet_name=sheet_name, cells=counts[group]))
    return records


def configure_numba_cache() -> None:
    cache_root = Path(tempfile.gettempdir()) / f"fusemap-numba-{os.getuid()}"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_root))


def import_scanpy() -> Any:
    configure_numba_cache()
    return importlib.import_module("scanpy")


def rapids_available(device: int) -> bool:
    if importlib.util.find_spec("rapids_singlecell") is None or importlib.util.find_spec("cupy") is None:
        return False
    try:
        cupy = importlib.import_module("cupy")
        return device < int(cupy.cuda.runtime.getDeviceCount())
    except Exception:
        return False


def select_backend(requested: str, device: int) -> str:
    if requested == "scanpy":
        return requested
    available = rapids_available(device)
    if requested == "rapids" and not available:
        raise RuntimeError(
            "RAPIDS backend requested but rapids_singlecell, CuPy, and the selected CUDA device "
            "are not all available"
        )
    return "rapids" if available else "scanpy"


def rank_with_scanpy(
    adata: ad.AnnData,
    scanpy: Any,
    groupby: str,
    target_sum: float,
) -> None:
    scanpy.pp.normalize_total(adata, target_sum=target_sum)
    scanpy.pp.log1p(adata)
    adata.layers[LOG_NORMALIZED_LAYER] = adata.X.copy()
    scanpy.tl.rank_genes_groups(
        adata,
        groupby,
        method="wilcoxon",
        reference="rest",
        use_raw=False,
        layer=LOG_NORMALIZED_LAYER,
        pts=True,
        n_genes=adata.n_vars,
    )


def rank_with_rapids(
    adata: ad.AnnData,
    groupby: str,
    target_sum: float,
    device: int,
) -> None:
    cupy = importlib.import_module("cupy")
    rapids = importlib.import_module("rapids_singlecell")
    with cupy.cuda.Device(device):
        rapids.get.anndata_to_GPU(adata, convert_all=False)
        rapids.pp.normalize_total(adata, target_sum=target_sum)
        rapids.pp.log1p(adata)
        adata.layers[LOG_NORMALIZED_LAYER] = adata.X.copy()
        rapids.tl.rank_genes_groups(
            adata,
            groupby,
            method="wilcoxon",
            reference="rest",
            use_raw=False,
            layer=LOG_NORMALIZED_LAYER,
            pts=True,
            n_genes=adata.n_vars,
        )
        rapids.get.anndata_to_CPU(adata, convert_all=True)


def atomic_output_path(destination: Path) -> Path:
    return destination.with_name(f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}")


def write_marker_workbook(
    adata: ad.AnnData,
    records: Sequence[SheetRecord],
    ranking_key: str,
    output_path: Path,
    rank_genes_groups_df: Callable[..., pd.DataFrame],
) -> None:
    temporary_path = atomic_output_path(output_path)
    try:
        with pd.ExcelWriter(temporary_path, engine="openpyxl", mode="w") as writer:
            for record in records:
                frame = rank_genes_groups_df(adata, group=record.group, key=ranking_key)
                frame.to_excel(writer, sheet_name=record.sheet_name)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_summary(
    path: Path,
    args: argparse.Namespace,
    adata: ad.AnnData,
    backend: str,
    records: Sequence[SheetRecord],
    output_xlsx: Path,
    filtered_xlsx: Path,
    sheet_map: Path,
    elapsed_seconds: float,
    source_cells: int,
    excluded_small_groups: dict[str, int],
) -> None:
    payload = {
        "input_h5ad": str(args.input_h5ad.resolve()),
        "input_layer": args.input_layer,
        "groupby": args.groupby,
        "source_cells": source_cells,
        "cells": int(adata.n_obs),
        "genes": int(adata.n_vars),
        "groups": len(records),
        "backend": backend,
        "device": args.device if backend == "rapids" else None,
        "method": "wilcoxon",
        "reference": "rest",
        "target_sum": args.target_sum,
        "ranking_layer": LOG_NORMALIZED_LAYER,
        "pts": True,
        "min_in_group_fraction": args.min_in_group_fraction,
        "max_out_group_fraction": args.max_out_group_fraction,
        "small_group_policy": args.small_group_policy,
        "excluded_small_groups": excluded_small_groups,
        "elapsed_seconds": elapsed_seconds,
        "software": {
            "anndata": package_version("anndata"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scanpy": package_version("scanpy"),
            "rapids_singlecell": package_version("rapids-singlecell"),
        },
        "outputs": {
            "markers": {"path": str(output_xlsx.resolve()), "sha256": sha256(output_xlsx)},
            "filtered_markers": {
                "path": str(filtered_xlsx.resolve()),
                "sha256": sha256(filtered_xlsx),
            },
            "sheet_names": {"path": str(sheet_map.resolve()), "sha256": sha256(sheet_map)},
        },
        "sheet_names": [asdict(record) for record in records],
    }
    temporary_path = atomic_output_path(path)
    try:
        temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict[str, Path]:
    args.input_h5ad = args.input_h5ad.expanduser().resolve()
    args.output_xlsx = args.output_xlsx.expanduser().resolve()
    validate_parameters(args)
    filtered_xlsx, sheet_map, summary = derived_output_paths(args.output_xlsx)
    outputs = (args.output_xlsx, filtered_xlsx, sheet_map, summary)
    ensure_outputs_available(outputs, args.overwrite)

    started = time.monotonic()
    logging.info("Loading %s", args.input_h5ad)
    adata = ad.read_h5ad(args.input_h5ad)
    select_expression_matrix(adata, args.input_layer)
    validate_expression_matrix(adata, args.allow_noninteger)
    source_cells = int(adata.n_obs)
    adata, excluded_small_groups = apply_small_group_policy(
        adata,
        args.groupby,
        args.small_group_policy,
    )
    groups, counts = categorical_groups(adata, args.groupby)
    records = build_sheet_records(groups, counts)

    backend = select_backend(args.backend, args.device)
    logging.info(
        "Ranking %d genes across %d %s groups and %d cells with %s",
        adata.n_vars,
        len(records),
        args.groupby,
        adata.n_obs,
        backend,
    )
    scanpy = import_scanpy()
    if backend == "rapids":
        rank_with_rapids(adata, args.groupby, args.target_sum, args.device)
    else:
        rank_with_scanpy(adata, scanpy, args.groupby, args.target_sum)

    scanpy.tl.filter_rank_genes_groups(
        adata,
        min_in_group_fraction=args.min_in_group_fraction,
        max_out_group_fraction=args.max_out_group_fraction,
    )
    write_marker_workbook(
        adata,
        records,
        RANKING_KEY,
        args.output_xlsx,
        scanpy.get.rank_genes_groups_df,
    )
    write_marker_workbook(
        adata,
        records,
        FILTERED_RANKING_KEY,
        filtered_xlsx,
        scanpy.get.rank_genes_groups_df,
    )
    pd.DataFrame(asdict(record) for record in records).to_csv(sheet_map, index=False)
    elapsed_seconds = time.monotonic() - started
    write_summary(
        summary,
        args,
        adata,
        backend,
        records,
        args.output_xlsx,
        filtered_xlsx,
        sheet_map,
        elapsed_seconds,
        source_cells,
        excluded_small_groups,
    )
    logging.info("Wrote %s and %s in %.1f seconds", args.output_xlsx, filtered_xlsx, elapsed_seconds)
    return {
        "markers": args.output_xlsx,
        "filtered_markers": filtered_xlsx,
        "sheet_names": sheet_map,
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
