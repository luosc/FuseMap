#!/usr/bin/env python3
"""Run Tutorial-I joint FuseMap integration on well06, well07, and A3."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/fusemap_numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fusemap_mpl_cache")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import anndata as ad
import numpy as np
import pandas as pd
import torch
from easydict import EasyDict


HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("FUSEMAP_RUN_CONFIG", HERE / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text())
LABEL_KEY = CONFIG["primary_reference_label"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def install_scheduler_compatibility() -> None:
    """Accept the removed PyTorch ``verbose`` kwarg without changing author files."""
    original = torch.optim.lr_scheduler.ReduceLROnPlateau
    if "verbose" in inspect.signature(original).parameters:
        return

    class CompatibleReduceLROnPlateau(original):
        def __init__(self, optimizer, *args, verbose=None, **kwargs):
            super().__init__(optimizer, *args, **kwargs)

    torch.optim.lr_scheduler.ReduceLROnPlateau = CompatibleReduceLROnPlateau


def load_author_fusemap():
    author_root = Path(CONFIG["author_source_root"]).resolve()
    sys.path.insert(0, str(author_root))
    install_scheduler_compatibility()

    import fusemap
    from fusemap import ModelType, seed_all, setup_logging
    from fusemap.spatial_integrate import spatial_integrate

    package_path = Path(fusemap.__file__).resolve()
    function_path = Path(inspect.getfile(spatial_integrate)).resolve()
    if author_root not in package_path.parents or author_root not in function_path.parents:
        raise RuntimeError(
            f"Wrong FuseMap import: package={package_path}, spatial_integrate={function_path}"
        )
    return fusemap, ModelType, seed_all, setup_logging, spatial_integrate


def audit_spatial_branch(fusemap) -> dict:
    """Prove that coordinates affect the encoder and spatial losses are present."""
    from fusemap.loss import compute_ae_loss, compute_dis_loss
    from fusemap.model import FuseMapEncoder
    from fusemap.train_model import read_model, train_model

    torch.manual_seed(0)
    encoder = FuseMapEncoder(4, 8, 3, dropout_rate=0.0)
    encoder.eval()
    expression = torch.tensor(
        [
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 3.0, 0.0, 1.0],
            [2.0, 1.0, 0.0, 0.0],
        ]
    )
    identity = torch.eye(3)
    mixed_neighbors = torch.tensor(
        [
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ]
    )
    with torch.no_grad():
        identity_output = encoder(expression, identity)
        mixed_output = encoder(expression, mixed_neighbors)

    identity_spatial = identity_output[2]
    mixed_spatial = mixed_output[2]
    if identity_spatial is None or mixed_spatial is None:
        raise RuntimeError("FuseMap encoder returned no spatial embedding")
    if not torch.allclose(identity_output[3], mixed_output[3]):
        raise RuntimeError("Single-cell latent changed when only adjacency changed")
    if torch.allclose(identity_spatial, mixed_spatial):
        raise RuntimeError("Spatial latent did not change when adjacency changed")

    source_requirements = {
        "compute_dis_loss": (compute_dis_loss, "loss_dis_spatial"),
        "compute_ae_loss": (compute_ae_loss, "z_spatial_all"),
        "train_model": (train_model, "balance_weight_spatial"),
        "read_model": (read_model, "latent_embeddings_all_spatial"),
    }
    for name, (function, required_text) in source_requirements.items():
        if required_text not in inspect.getsource(function):
            raise RuntimeError(f"Spatial branch audit failed for {name}: missing {required_text}")

    return {
        "status": "active",
        "fusemap_root": str(Path(fusemap.__file__).resolve().parent.parent),
        "encoder_spatial_output": True,
        "adjacency_changes_spatial_embedding": True,
        "spatial_discriminator_loss": True,
        "spatial_autoencoder_loss": True,
        "spatial_balancing_weights": True,
        "spatial_embeddings_saved": True,
    }


def stratified_smoke(adata: ad.AnnData, cells_per_class: int, seed: int) -> ad.AnnData:
    labels = adata.obs[LABEL_KEY].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for label in sorted(np.unique(labels)):
        candidates = np.flatnonzero(labels == label)
        take = min(cells_per_class, candidates.size)
        selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
    return adata[np.sort(np.asarray(selected, dtype=int))].copy()


def random_smoke(adata: ad.AnnData, n_obs: int, seed: int) -> ad.AnnData:
    if adata.n_obs <= n_obs:
        return adata.copy()
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(adata.n_obs, size=n_obs, replace=False))
    return adata[selected].copy()


def load_input(path: Path, sample: str, role: str) -> ad.AnnData:
    data = ad.read_h5ad(path)
    if "spatial" not in data.obsm:
        raise ValueError(f"{path} lacks obsm['spatial']")
    coords = np.asarray(data.obsm["spatial"])
    if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords[:, :2]).all():
        raise ValueError(f"{path} has invalid spatial coordinates")
    if not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError(f"{path} must have unique observation and gene identifiers")

    data.obs["source_obs_name"] = data.obs_names.astype(str)
    data.obs["x"] = coords[:, 0]
    data.obs["y"] = coords[:, 1]
    data.obs["name"] = sample
    data.obs["file_name"] = sample
    data.obs["fusemap_input_role"] = role
    if LABEL_KEY not in data.obs:
        data.obs[LABEL_KEY] = "nan"
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"))
    parser.add_argument("--check-only", action="store_true")
    args_cli = parser.parse_args()

    if not args_cli.check_only and args_cli.mode is None:
        parser.error("--mode is required unless --check-only is used")

    if not torch.cuda.is_available() and not args_cli.check_only:
        raise RuntimeError("CUDA is not available; FuseMap training must not silently run on CPU")
    fusemap, ModelType, seed_all, setup_logging, spatial_integrate = load_author_fusemap()
    spatial_branch = None
    if CONFIG.get("require_spatial_outputs", False):
        spatial_branch = audit_spatial_branch(fusemap)
    if args_cli.check_only:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "fusemap": str(Path(fusemap.__file__).resolve()),
                    "spatial_integrate": str(Path(inspect.getfile(spatial_integrate)).resolve()),
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device_count": torch.cuda.device_count(),
                    "config": str(CONFIG_PATH),
                    "spatial_branch": spatial_branch,
                },
                indent=2,
            )
        )
        return

    seed = int(CONFIG["random_seed"])
    seed_all(seed)
    work_root = Path(CONFIG["work_root"])
    output_dir = work_root / args_cli.mode
    reports_dir = work_root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(output_dir))

    reference_paths = [Path(item["path"]) for item in CONFIG["reference_inputs"]]
    prepared_a3 = Path(CONFIG["prepared_a3"])
    paths = reference_paths + [prepared_a3]
    samples = CONFIG["sample_order"]
    roles = ["reference", "reference", "query"]

    datasets = [load_input(path, sample, role) for path, sample, role in zip(paths, samples, roles)]
    if args_cli.mode == "smoke":
        per_class = int(CONFIG["smoke_reference_cells_per_class"])
        datasets[0] = stratified_smoke(datasets[0], per_class, seed)
        datasets[1] = stratified_smoke(datasets[1], per_class, seed + 1)
        datasets[2] = random_smoke(datasets[2], int(CONFIG["smoke_a3_cells"]), seed + 2)

    gene_sets = [set(data.var_names.str.upper()) for data in datasets]
    shared_genes = set.intersection(*gene_sets)
    union_genes = set.union(*gene_sets)
    input_summary = []
    for path, sample, role, data in zip(paths, samples, roles, datasets):
        input_summary.append(
            {
                "sample": sample,
                "role": role,
                "path": str(path),
                "sha256": sha256(path),
                "n_obs_used": int(data.n_obs),
                "n_vars": int(data.n_vars),
                "label_counts": (
                    data.obs[LABEL_KEY].astype(str).value_counts().sort_index().to_dict()
                    if role == "reference"
                    else None
                ),
            }
        )

    manifest_path = reports_dir / f"integration_{args_cli.mode}.manifest.json"
    manifest = {
        "run_id": CONFIG["run_id"],
        "mode": args_cli.mode,
        "status": "running",
        "started_utc": utc_now(),
        "tutorial_url": CONFIG["tutorial_url"],
        "config_path": str(CONFIG_PATH),
        "author_source_root": CONFIG["author_source_root"],
        "fusemap_import": str(Path(fusemap.__file__).resolve()),
        "spatial_integrate_import": str(Path(inspect.getfile(spatial_integrate)).resolve()),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "sample_order": samples,
        "inputs": input_summary,
        "shared_gene_count_all_three": len(shared_genes),
        "union_gene_count_all_three": len(union_genes),
        "primary_reference_label": LABEL_KEY,
        "excluded_training_label": "Unannotated",
        "output_dir": str(output_dir),
        "compatibility_adjustments": [
            "Ignore removed ReduceLROnPlateau(verbose=...) argument at runtime; author files unchanged"
        ],
        "spatial_branch": spatial_branch,
    }
    atomic_json(manifest, manifest_path)

    model_args = EasyDict(
        output_save_dir=str(output_dir),
        keep_celltype=LABEL_KEY,
        keep_tissueregion="",
        use_llm_gene_embedding="false",
        pretrain_model_path="",
    )
    pd.DataFrame({key: [value] for key, value in vars(model_args).items()}).to_csv(
        output_dir / "config.csv", index=False
    )

    try:
        spatial_integrate(
            datasets,
            model_args,
            CONFIG["kneighbor"],
            CONFIG["input_identity"],
        )
        required = [
            output_dir / "trained_model" / "FuseMap_pretrain_model_final.pt",
            output_dir / "trained_model" / "FuseMap_final_model_final.pt",
            output_dir / "latent_embeddings_all_single_final.pkl",
            output_dir / "ad_celltype_embedding.h5ad",
            output_dir / "ad_gene_embedding.h5ad",
        ]
        if CONFIG.get("require_spatial_outputs", False):
            required.extend(
                [
                    output_dir / "latent_embeddings_all_spatial_pretrain.pkl",
                    output_dir / "latent_embeddings_all_spatial_final.pkl",
                    output_dir / "balance_weight_spatial.pkl",
                    output_dir / "ad_tissueregion_embedding.h5ad",
                ]
            )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"FuseMap returned without required outputs: {missing}")
        embedding = ad.read_h5ad(output_dir / "ad_celltype_embedding.h5ad", backed="r")
        expected = sum(data.n_obs for data in datasets)
        if embedding.n_obs != expected:
            raise RuntimeError(f"Embedding row count {embedding.n_obs} != expected {expected}")
        spatial_embedding_shape = None
        if CONFIG.get("require_spatial_outputs", False):
            spatial_embedding = ad.read_h5ad(
                output_dir / "ad_tissueregion_embedding.h5ad", backed="r"
            )
            if spatial_embedding.n_obs != expected:
                raise RuntimeError(
                    f"Spatial embedding row count {spatial_embedding.n_obs} != expected {expected}"
                )
            spatial_embedding_shape = [
                int(spatial_embedding.n_obs),
                int(spatial_embedding.n_vars),
            ]
            spatial_embedding.file.close()
        manifest.update(
            {
                "status": "complete",
                "completed_utc": utc_now(),
                "embedding_shape": [int(embedding.n_obs), int(embedding.n_vars)],
                "spatial_embedding_shape": spatial_embedding_shape,
                "required_outputs": {
                    str(path.relative_to(output_dir)): {
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                    for path in required
                },
            }
        )
        embedding.file.close()
    except Exception as exc:
        manifest.update({"status": "failed", "failed_utc": utc_now(), "error": repr(exc)})
        atomic_json(manifest, manifest_path)
        raise

    atomic_json(manifest, manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
