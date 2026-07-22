#!/usr/bin/env python3
"""Prepare one standardized monolithic FuseMap cell-typing input.

The preprocessing sample H5AD is retained as the scientific source.  The
mapping matrix comes from the corresponding Projectome base-gene materialized
H5AD, restricted to the QC-passed cell axis of its clustered H5AD.  This keeps
raw base-gene counts while applying one shared downstream preparation contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5ad", required=True, type=Path)
    parser.add_argument("--base-gene-h5ad", required=True, type=Path)
    parser.add_argument("--clustered-h5ad", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--voxel-size-xy-um", default=0.1102, type=float)
    parser.add_argument("--voxel-size-z-um", default=0.5, type=float)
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


def matrix_values(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.data
    return np.asarray(matrix)


def validate_counts(data: ad.AnnData) -> None:
    values = matrix_values(data.X)
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"Expression matrix is not numeric: {values.dtype}")
    if not np.isfinite(values).all():
        raise ValueError("Expression matrix contains non-finite values")
    if values.size and values.min() < 0:
        raise ValueError("Expression matrix contains negative values")
    if values.size and not np.allclose(values, np.rint(values)):
        raise ValueError("Expression matrix does not contain raw integer-like counts")


def main() -> int:
    args = parse_args()
    source_h5ad = args.source_h5ad.resolve()
    base_gene_h5ad = args.base_gene_h5ad.resolve()
    clustered_h5ad = args.clustered_h5ad.resolve()
    output = args.output.resolve()

    for path in (source_h5ad, base_gene_h5ad, clustered_h5ad):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.voxel_size_xy_um <= 0 or args.voxel_size_z_um <= 0:
        raise ValueError("Voxel sizes must be positive")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}")

    source = ad.read_h5ad(source_h5ad, backed="r")
    raw = ad.read_h5ad(base_gene_h5ad, backed="r")
    clustered = ad.read_h5ad(clustered_h5ad, backed="r")
    try:
        if raw.obs_names.has_duplicates or clustered.obs_names.has_duplicates:
            raise ValueError("Base-gene and clustered cell IDs must be unique")
        if raw.var_names.has_duplicates or clustered.var_names.has_duplicates:
            raise ValueError("Base-gene and clustered gene names must be unique")
        if not raw.var_names.equals(clustered.var_names):
            raise ValueError("Base-gene and clustered gene axes differ")
        if source.n_obs != raw.n_obs:
            raise ValueError(
                "Source and base-gene H5AD cell counts differ: "
                f"{source.n_obs} != {raw.n_obs}"
            )
        if not source.obs_names.equals(raw.obs_names):
            raise ValueError("Source and base-gene H5AD cell axes differ")

        required_obs = {"global_x", "global_y", "global_z"}
        missing_obs = sorted(required_obs - set(clustered.obs.columns))
        if missing_obs:
            raise ValueError(f"Clustered H5AD is missing obs columns: {missing_obs}")

        raw_indices = raw.obs_names.get_indexer(clustered.obs_names)
        if np.any(raw_indices < 0):
            raise ValueError("Some QC-passed cells are absent from the base-gene H5AD")
        if np.any(np.diff(raw_indices) <= 0):
            raise ValueError(
                "QC-passed cells do not preserve base-gene H5AD row order"
            )

        prepared = raw[raw_indices, :].to_memory()
        validate_counts(prepared)
        for column in clustered.obs.columns:
            prepared.obs[column] = clustered.obs.loc[
                prepared.obs_names, column
            ].to_numpy()

        input_name = f"{args.condition}_{args.run_id}"
        prepared.obs["x"] = (
            prepared.obs["global_x"].to_numpy(dtype=np.float64)
            * args.voxel_size_xy_um
        )
        prepared.obs["y"] = (
            prepared.obs["global_y"].to_numpy(dtype=np.float64)
            * args.voxel_size_xy_um
        )
        prepared.obs["z"] = (
            prepared.obs["global_z"].to_numpy(dtype=np.float64)
            * args.voxel_size_z_um
        )
        if not np.isfinite(
            prepared.obs[["x", "y", "z"]].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError("Prepared physical coordinates contain non-finite values")
        prepared.obs["name"] = input_name
        prepared.obs["file_name"] = f"{input_name}.h5ad"
        prepared.obs["core_block"] = "main"
        prepared.obs["mapping_block"] = "main"
        prepared.obs["is_core"] = True

        input_hashes = {
            "source_h5ad": sha256(source_h5ad),
            "base_gene_h5ad": sha256(base_gene_h5ad),
            "clustered_h5ad": sha256(clustered_h5ad),
        }
        prepared.uns["fusemap_evaluation_input"] = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": args.run_id,
            "condition": args.condition,
            "source_preprocessing_h5ad": str(source_h5ad),
            "base_gene_h5ad": str(base_gene_h5ad),
            "clustered_h5ad": str(clustered_h5ad),
            "voxel_size_xy_um": args.voxel_size_xy_um,
            "voxel_size_z_um": args.voxel_size_z_um,
            "coordinate_semantics": (
                "x/y/z are physical micrometers derived from "
                "global_x/global_y/global_z"
            ),
            "matrix_semantics": (
                "raw A-D probe variants aggregated to base-gene counts by the "
                "standard Projectome cell_typing_v1 materialization"
            ),
            "selection_semantics": (
                "QC-passed cell axis taken from the corresponding clustered H5AD"
            ),
            "input_sha256": input_hashes,
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.stem}.tmp{output.suffix}")
        prepared.write_h5ad(temporary, compression="lzf")
        temporary.replace(output)
        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": args.run_id,
            "condition": args.condition,
            "source_preprocessing_h5ad": {
                "path": str(source_h5ad),
                "shape": [int(source.n_obs), int(source.n_vars)],
                "sha256": input_hashes["source_h5ad"],
            },
            "base_gene_h5ad": {
                "path": str(base_gene_h5ad),
                "shape": [int(raw.n_obs), int(raw.n_vars)],
                "sha256": input_hashes["base_gene_h5ad"],
            },
            "clustered_h5ad": {
                "path": str(clustered_h5ad),
                "shape": [int(clustered.n_obs), int(clustered.n_vars)],
                "sha256": input_hashes["clustered_h5ad"],
            },
            "prepared_h5ad": {
                "path": str(output),
                "shape": [int(prepared.n_obs), int(prepared.n_vars)],
                "bytes": output.stat().st_size,
                "sha256": sha256(output),
            },
            "voxel_size_xy_um": args.voxel_size_xy_um,
            "voxel_size_z_um": args.voxel_size_z_um,
        }
        write_json(output.with_suffix(".manifest.json"), manifest)
    finally:
        source.file.close()
        raw.file.close()
        clustered.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
