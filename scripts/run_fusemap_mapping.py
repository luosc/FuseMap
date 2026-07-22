#!/usr/bin/env python3
"""Map one prepared spatial H5AD to molCCF on one visible CUDA GPU.

This is the condition-independent form of the runner validated for A3 run
0721d.  Input preparation and downstream reporting live outside this script so
the same mapping implementation can be reused across preprocessing results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

if "NUMBA_CACHE_DIR" not in os.environ:
    numba_cache = Path(tempfile.gettempdir()) / f"fusemap-numba-{os.getuid()}"
    numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(numba_cache)
if "MPLCONFIGDIR" not in os.environ:
    matplotlib_cache = Path(tempfile.gettempdir()) / f"fusemap-matplotlib-{os.getuid()}"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_cache)

import anndata
import dgl
import numpy as np
import pandas as pd
import scanpy as sc
import sklearn
import torch
from torch.utils.data import DataLoader, TensorDataset

import fusemap as fusemap_package
from fusemap import seed_all, spatial_map
from fusemap.utils import NNTransfer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--molccf", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument(
        "--graph-method",
        default="delaunay3d",
        choices=("delaunay", "delaunay3d"),
    )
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


def git_head(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()


def predict_labels(
    embedding_path: Path,
    label_key: str,
    labels_path: Path,
    weights_path: Path,
    device: torch.device,
) -> sc.AnnData:
    embedding = sc.read_h5ad(embedding_path)
    with labels_path.open("rb") as stream:
        labels = np.asarray(pickle.load(stream))

    model = NNTransfer(input_dim=64, output_dim=len(labels))
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    dataset = TensorDataset(
        torch.as_tensor(np.asarray(embedding.X), dtype=torch.float32)
    )
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False)
    predictions: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    margins: list[np.ndarray] = []
    with torch.no_grad():
        for (inputs,) in dataloader:
            probabilities = torch.softmax(model(inputs.to(device)), dim=1)
            top_two = torch.topk(probabilities, k=2, dim=1)
            predictions.append(top_two.indices[:, 0].cpu().numpy())
            scores.append(top_two.values[:, 0].cpu().numpy())
            margins.append(
                (top_two.values[:, 0] - top_two.values[:, 1]).cpu().numpy()
            )

    predicted_indices = np.concatenate(predictions)
    embedding.obs[label_key] = pd.Categorical(
        labels[predicted_indices], categories=labels
    )
    embedding.obs[f"{label_key}_score"] = np.concatenate(scores)
    embedding.obs[f"{label_key}_margin"] = np.concatenate(margins)
    embedding.write_h5ad(embedding_path)
    return embedding


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    molccf = args.molccf.resolve()
    run_dir = args.run_dir.resolve()
    output_dir = run_dir / "output"
    artifact_dir = run_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    required = [
        input_path,
        molccf / "trained_model/FuseMap_final_model_final.pt",
        molccf / "ad_gene_embedding.h5ad",
        molccf / "latent_embeddings_all_single_final.pkl",
        molccf / "latent_embeddings_all_spatial_final.pkl",
        molccf / "transfer/NNtransfer_cell_type_main_STARmap.pt",
        molccf / "transfer/NNtransfer_tissue_region_main_STARmap.pt",
        molccf / "transfer/le_gt_cell_type_main_STARmap.pkl",
        molccf / "transfer/le_gt_tissue_region_main_STARmap.pkl",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A CUDA GPU is required")

    started = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    source_root = Path(fusemap_package.__file__).resolve().parents[1]
    manifest = {
        "schema_version": 1,
        "run_id": args.run_id,
        "condition": args.condition,
        "started_at_utc": started.isoformat(),
        "input": {
            "path": str(input_path),
            "bytes": input_path.stat().st_size,
            "sha256": sha256(input_path),
        },
        "molccf": str(molccf),
        "graph_method": args.graph_method,
        "seed": 0,
        "fusemap_source": str(source_root),
        "fusemap_commit": git_head(source_root),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": {
            "name": torch.cuda.get_device_name(0),
            "memory_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "cuda_runtime": torch.version.cuda,
        },
        "versions": {
            "python": platform.python_version(),
            "anndata": anndata.__version__,
            "dgl": dgl.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scanpy": sc.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
    }
    write_json(artifact_dir / "run_manifest.json", manifest)

    seed_all(0)
    data = sc.read_h5ad(input_path)
    required_obs = {
        "x",
        "y",
        "z",
        "name",
        "file_name",
        "core_block",
        "mapping_block",
        "is_core",
    }
    missing_obs = sorted(required_obs - set(data.obs.columns))
    if missing_obs:
        raise ValueError(f"Missing required obs columns: {missing_obs}")
    if not np.isfinite(
        data.obs[["x", "y", "z"]].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Input contains non-finite coordinates")

    reference_genes = sc.read_h5ad(molccf / "ad_gene_embedding.h5ad", backed="r")
    try:
        reference_gene_names = set(reference_genes.obs_names.astype(str))
    finally:
        reference_genes.file.close()
    input_gene_names = {str(name).upper() for name in data.var_names}
    manifest["input_shape"] = [int(data.n_obs), int(data.n_vars)]
    manifest["reference_gene_matches"] = len(
        input_gene_names.intersection(reference_gene_names)
    )
    manifest["core_cells"] = int(data.obs["is_core"].sum())
    manifest["coordinate_ranges_um"] = {
        axis: [float(data.obs[axis].min()), float(data.obs[axis].max())]
        for axis in ("x", "y", "z")
    }
    write_json(artifact_dir / "run_manifest.json", manifest)

    map_args = SimpleNamespace(
        pretrain_model_path=str(molccf),
        output_save_dir=str(output_dir),
        use_llm_gene_embedding="false",
        keep_celltype="",
        keep_tissueregion="",
    )
    spatial_map([data], map_args, [args.graph_method], ["ST"])

    cell_embedding_path = output_dir / "ad_celltype_embedding.h5ad"
    region_embedding_path = output_dir / "ad_tissueregion_embedding.h5ad"
    cell_embedding = predict_labels(
        cell_embedding_path,
        "fusemap_celltype",
        molccf / "transfer/le_gt_cell_type_main_STARmap.pkl",
        molccf / "transfer/NNtransfer_cell_type_main_STARmap.pt",
        device,
    )
    region_embedding = predict_labels(
        region_embedding_path,
        "fusemap_tissueregion",
        molccf / "transfer/le_gt_tissue_region_main_STARmap.pkl",
        molccf / "transfer/NNtransfer_tissue_region_main_STARmap.pt",
        device,
    )

    if not cell_embedding.obs_names.equals(region_embedding.obs_names):
        raise ValueError(
            "Cell-type and tissue-region outputs have different cell axes"
        )
    if not cell_embedding.obs_names.equals(data.obs_names):
        raise ValueError("FuseMap output cell IDs differ from the prepared input")

    predictions = cell_embedding.obs.copy()
    for column in (
        "fusemap_tissueregion",
        "fusemap_tissueregion_score",
        "fusemap_tissueregion_margin",
    ):
        predictions[column] = region_embedding.obs.loc[predictions.index, column]
    predictions.index.name = "cell_id"
    predictions.to_csv(artifact_dir / "predictions.csv.gz", compression="gzip")

    cell_counts = predictions["fusemap_celltype"].value_counts().sort_index()
    region_counts = predictions["fusemap_tissueregion"].value_counts().sort_index()
    cell_counts = cell_counts[cell_counts > 0]
    region_counts = region_counts[region_counts > 0]
    cell_counts.rename_axis("fusemap_celltype").rename("count").to_csv(
        artifact_dir / "celltype_counts.csv"
    )
    region_counts.rename_axis("fusemap_tissueregion").rename("count").to_csv(
        artifact_dir / "tissueregion_counts.csv"
    )

    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_seconds"] = time.monotonic() - started_monotonic
    manifest["output_shape"] = [
        int(cell_embedding.n_obs),
        int(cell_embedding.n_vars),
    ]
    manifest["cell_types_present"] = int(cell_counts.size)
    manifest["tissue_regions_present"] = int(region_counts.size)
    manifest["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    manifest["outputs"] = {
        str(path.relative_to(run_dir)): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in (
            cell_embedding_path,
            region_embedding_path,
            artifact_dir / "predictions.csv.gz",
            artifact_dir / "celltype_counts.csv",
            artifact_dir / "tissueregion_counts.csv",
        )
    }
    write_json(artifact_dir / "run_manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
