#!/usr/bin/env python3
"""Create a label-clean A3 query H5AD for the author-approved FuseMap workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/fusemap_numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fusemap_mpl_cache")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import anndata as ad
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("FUSEMAP_RUN_CONFIG", HERE / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text())


def sha256(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_path = Path(CONFIG["a3_source"])
    output_path = Path(CONFIG["prepared_a3"])
    manifest_path = output_path.parent / "A3_0728a_fusemap_query.manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    actual_source_hash = sha256(source_path)
    if actual_source_hash != CONFIG["a3_source_sha256"]:
        raise RuntimeError(
            f"A3 source hash changed: {actual_source_hash} != {CONFIG['a3_source_sha256']}"
        )

    if output_path.exists() and manifest_path.exists() and not args.force:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("source_sha256") == actual_source_hash:
            print(f"Prepared query already exists and matches source: {output_path}")
            return

    source = ad.read_h5ad(source_path)
    if "spatial" not in source.obsm:
        raise ValueError("A3 source lacks obsm['spatial']")
    spatial = np.asarray(source.obsm["spatial"])
    if spatial.ndim != 2 or spatial.shape[1] < 2 or not np.isfinite(spatial[:, :2]).all():
        raise ValueError("A3 obsm['spatial'] must contain finite 2D coordinates")
    if not source.obs_names.is_unique or not source.var_names.is_unique:
        raise ValueError("A3 observation and gene identifiers must be unique")

    provenance_columns = [
        "sample",
        "sample_id",
        "condition",
        "fov_id",
        "volume",
        "seg_label",
        "fov_x",
        "fov_y",
        "fov_z",
        "global_x",
        "global_y",
        "global_z",
        "unique_index",
        "total_counts",
    ]
    retained = [column for column in provenance_columns if column in source.obs.columns]
    obs = source.obs[retained].copy()
    obs["source_obs_name"] = source.obs_names.astype(str)
    obs["fusemap_input_role"] = "query"
    obs["fusemap_sample"] = "A3_0728a"

    query = ad.AnnData(X=source.X.copy(), obs=obs, var=source.var.copy())
    query.obsm["spatial"] = spatial[:, :2].copy()
    query.uns["fusemap_input_provenance"] = {
        "source_path": str(source_path),
        "source_sha256": actual_source_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "retained_obs_columns": retained,
        "excluded_existing_annotation_prefixes": ["harmony", "scvi", "leiden"],
    }

    tmp_path = output_path.with_name(output_path.name + ".tmp.h5ad")
    query.write_h5ad(tmp_path, compression="lzf")
    tmp_path.replace(output_path)
    output_hash = sha256(output_path)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": actual_source_hash,
        "output_path": str(output_path),
        "output_sha256": output_hash,
        "n_obs": int(query.n_obs),
        "n_vars": int(query.n_vars),
        "matrix_dtype": str(query.X.dtype),
        "retained_obs_columns": list(query.obs.columns),
        "layers": list(query.layers.keys()),
        "obsm": list(query.obsm.keys()),
    }
    atomic_json(manifest, manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
