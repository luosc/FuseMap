#!/usr/bin/env python3
"""Train the Tutorial-I NNTransfer classifier on both references and label A3."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/fusemap_numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fusemap_mpl_cache")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import anndata as ad
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("FUSEMAP_RUN_CONFIG", HERE / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text())
LABEL_KEY = CONFIG["primary_reference_label"]


def atomic_json(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def split_per_class(encoded: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []
    for label in np.unique(encoded):
        indices = np.flatnonzero(encoded == label)
        rng.shuffle(indices)
        n_test = max(1, int(round(indices.size * 0.10)))
        n_validation = max(1, int(round(indices.size * 0.10)))
        if indices.size - n_test - n_validation < 1:
            raise ValueError(f"Class {label} has too few cells for train/validation/test splitting")
        test.extend(indices[:n_test])
        validation.extend(indices[n_test : n_test + n_validation])
        train.extend(indices[n_test + n_validation :])
    return tuple(np.asarray(sorted(values), dtype=int) for values in (train, validation, test))


def make_loader(x: np.ndarray, y: np.ndarray | None, indices: np.ndarray, shuffle: bool) -> DataLoader:
    tensors = [torch.as_tensor(x[indices], dtype=torch.float32)]
    if y is not None:
        tensors.append(torch.as_tensor(y[indices], dtype=torch.long))
    return DataLoader(TensorDataset(*tensors), batch_size=1024, shuffle=shuffle)


def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    losses: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for inputs, target in loader:
            output = model(inputs.to(device))
            losses.append(float(criterion(output, target.to(device)).item()))
            predictions.append(output.argmax(dim=1).cpu().numpy())
            labels.append(target.numpy())
    return float(np.mean(losses)), np.concatenate(labels), np.concatenate(predictions)


def train_classifier(model, train_loader, validation_loader, class_weights, device, epochs=200):
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_state = deepcopy(model.state_dict())
    best_accuracy = -np.inf
    patience = 0
    history: list[dict] = []
    for epoch in range(epochs):
        model.train()
        train_losses: list[float] = []
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        validation_loss, truth, prediction = evaluate(model, validation_loader, device)
        accuracy = accuracy_score(truth, prediction)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": validation_loss,
                "validation_accuracy": accuracy,
            }
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience > 10:
            break
    model.load_state_dict(best_state)
    return history, float(best_accuracy)


def predict_probabilities(model, matrix: np.ndarray, device) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.as_tensor(matrix, dtype=torch.float32)), batch_size=4096)
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (inputs,) in loader:
            output = model(inputs.to(device))
            chunks.append(output.cpu().numpy())
    return np.vstack(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = parser.parse_args()

    seed = int(CONFIG["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    author_root = Path(CONFIG["author_source_root"]).resolve()
    sys.path.insert(0, str(author_root))
    from fusemap.model import NNTransfer

    work_root = Path(CONFIG["work_root"])
    embedding_path = work_root / args.mode / "ad_celltype_embedding.h5ad"
    output_dir = work_root / "label_transfer" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding = ad.read_h5ad(embedding_path)
    batches = embedding.obs["batch"].astype(str).to_numpy()
    labels = embedding.obs[LABEL_KEY].astype(str).to_numpy()
    reference_mask = np.isin(batches, ["sample0", "sample1"])
    annotated_mask = reference_mask & ~np.isin(labels, ["Unannotated", "nan", "NA", "None", ""])
    query_mask = batches == "sample2"
    if not query_mask.any() or not annotated_mask.any():
        raise RuntimeError("Could not identify annotated references and A3 query from FuseMap batch labels")

    x_reference = np.asarray(embedding.X[annotated_mask], dtype=np.float32)
    string_labels = labels[annotated_mask]
    encoder = LabelEncoder().fit(string_labels)
    y_reference = encoder.transform(string_labels)
    train_idx, validation_idx, test_idx = split_per_class(y_reference, seed)

    class_weights = sklearn.utils.class_weight.compute_class_weight(
        class_weight="balanced", classes=np.unique(y_reference), y=y_reference[train_idx]
    )
    train_loader = make_loader(x_reference, y_reference, train_idx, True)
    validation_loader = make_loader(x_reference, y_reference, validation_idx, False)
    test_loader = make_loader(x_reference, y_reference, test_idx, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NNTransfer(input_dim=x_reference.shape[1], output_dim=len(encoder.classes_)).to(device)
    history, best_validation_accuracy = train_classifier(
        model,
        train_loader,
        validation_loader,
        torch.as_tensor(class_weights, dtype=torch.float32),
        device,
    )
    _, test_truth, test_prediction = evaluate(model, test_loader, device)
    test_truth_labels = encoder.inverse_transform(test_truth)
    test_prediction_labels = encoder.inverse_transform(test_prediction)

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    report = classification_report(
        test_truth_labels,
        test_prediction_labels,
        labels=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / "heldout_classification_report.csv")
    pd.DataFrame(
        confusion_matrix(test_truth_labels, test_prediction_labels, labels=encoder.classes_),
        index=encoder.classes_,
        columns=encoder.classes_,
    ).to_csv(output_dir / "heldout_confusion_matrix.csv")

    model_path = output_dir / "NNTransfer_Main_molecular_cell_type.pt"
    torch.save(model.state_dict(), model_path)
    (output_dir / "label_encoder_classes.json").write_text(
        json.dumps(encoder.classes_.tolist(), indent=2) + "\n"
    )

    query_embedding = embedding[query_mask].copy()
    probabilities = predict_probabilities(model, np.asarray(query_embedding.X, dtype=np.float32), device)
    predicted_index = probabilities.argmax(axis=1)
    predicted_label = encoder.inverse_transform(predicted_index)
    confidence = probabilities.max(axis=1)
    uncertainty = 1.0 - confidence
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(axis=1)
    normalized_entropy = entropy / np.log(probabilities.shape[1])

    query_embedding.obs["fusemap_predicted_main_cell_type"] = predicted_label
    query_embedding.obs["fusemap_prediction_confidence"] = confidence
    query_embedding.obs["fusemap_prediction_uncertainty"] = uncertainty
    query_embedding.obs["fusemap_prediction_entropy_normalized"] = normalized_entropy
    query_embedding.write_h5ad(output_dir / "A3_0728a_fusemap_embedding_and_labels.h5ad", compression="lzf")

    source_ids = query_embedding.obs["source_obs_name"].astype(str).to_numpy()
    predictions = pd.DataFrame(
        {
            "source_obs_name": source_ids,
            "fusemap_predicted_main_cell_type": predicted_label,
            "fusemap_prediction_confidence": confidence,
            "fusemap_prediction_uncertainty": uncertainty,
            "fusemap_prediction_entropy_normalized": normalized_entropy,
        }
    ).set_index("source_obs_name")
    prepared_query_path = Path(CONFIG["prepared_a3"])
    prepared_query = ad.read_h5ad(prepared_query_path)
    if not prepared_query.obs_names.is_unique or not predictions.index.is_unique:
        raise RuntimeError("A3 identifiers must be unique for label alignment")
    if args.mode == "full":
        output_query = prepared_query
        labeled_name = "A3_0728a_fusemap_labeled.h5ad"
        aligned = predictions.reindex(output_query.obs_names)
        integrated = output_query.obs_names.isin(predictions.index)
        aligned["fusemap_integration_status"] = np.where(
            integrated, "integrated", "excluded_by_fusemap_preprocessing"
        )
    else:
        missing = predictions.index.difference(prepared_query.obs_names)
        if len(missing):
            raise RuntimeError(f"Smoke predictions contain {len(missing)} unknown A3 identifiers")
        output_query = prepared_query[predictions.index].copy()
        labeled_name = "A3_0728a_fusemap_labeled_smoke_subset.h5ad"
        aligned = predictions.loc[output_query.obs_names]
        aligned["fusemap_integration_status"] = "integrated"
    aligned.to_csv(output_dir / "A3_0728a_fusemap_labels.csv.gz", compression="gzip")
    for column in aligned.columns:
        output_query.obs[column] = aligned[column].to_numpy()
    embedding_by_id = pd.DataFrame(np.asarray(query_embedding.X), index=source_ids)
    if args.mode == "full":
        output_query.obsm["X_fusemap"] = embedding_by_id.reindex(output_query.obs_names).to_numpy()
    else:
        output_query.obsm["X_fusemap"] = embedding_by_id.loc[output_query.obs_names].to_numpy()
    output_query.uns["fusemap_label_transfer"] = {
        "integration_embedding": str(embedding_path),
        "reference_samples": ["well06", "well07"],
        "reference_label": LABEL_KEY,
        "excluded_reference_label": "Unannotated",
        "classifier": "FuseMap NNTransfer",
        "random_seed": seed,
    }
    output_query.write_h5ad(output_dir / labeled_name, compression="lzf")

    metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "device": str(device),
        "embedding_path": str(embedding_path),
        "n_reference_annotated": int(annotated_mask.sum()),
        "n_reference_unannotated_excluded": int((reference_mask & (labels == "Unannotated")).sum()),
        "n_classes": len(encoder.classes_),
        "classes": encoder.classes_.tolist(),
        "split_sizes": {
            "train": len(train_idx),
            "validation": len(validation_idx),
            "test": len(test_idx),
        },
        "best_validation_accuracy": best_validation_accuracy,
        "test_accuracy": float(accuracy_score(test_truth_labels, test_prediction_labels)),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(test_truth_labels, test_prediction_labels)
        ),
        "n_a3_predictions": int(query_mask.sum()),
        "n_a3_input": int(prepared_query.n_obs),
        "n_a3_excluded_by_fusemap_preprocessing": int(prepared_query.n_obs - query_mask.sum()),
        "mean_a3_confidence": float(confidence.mean()),
        "median_a3_confidence": float(np.median(confidence)),
        "prediction_counts": pd.Series(predicted_label).value_counts().sort_index().to_dict(),
        "model_path": str(model_path),
    }
    atomic_json(metrics, output_dir / "metrics.json")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
