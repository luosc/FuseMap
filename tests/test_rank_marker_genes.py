from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "rank_marker_genes.py"
SPEC = importlib.util.spec_from_file_location("rank_marker_genes", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
rank_marker_genes = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rank_marker_genes
SPEC.loader.exec_module(rank_marker_genes)


def test_build_sheet_records_handles_long_and_invalid_labels() -> None:
    groups = [
        "Telencephalon projecting excitatory neurons",
        "Hindbrain neurons/Spinal cord neurons",
    ]
    records = rank_marker_genes.build_sheet_records(groups, {groups[0]: 20, groups[1]: 10})

    assert [record.group for record in records] == groups
    assert [record.cells for record in records] == [20, 10]
    assert len({record.sheet_name.lower() for record in records}) == 2
    assert all(len(record.sheet_name) <= 31 for record in records)
    assert all("/" not in record.sheet_name for record in records)


def test_small_group_exclusion_preserves_the_original_annotations() -> None:
    labels = pd.Categorical(["A", "A", "B", "B", "singleton"])
    adata = ad.AnnData(
        X=np.ones((5, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"fusemap_celltype": labels},
            index=[f"cell_{index}" for index in range(5)],
        ),
        var=pd.DataFrame(index=["GeneA", "GeneB"]),
    )

    filtered, excluded = rank_marker_genes.apply_small_group_policy(
        adata,
        "fusemap_celltype",
        "exclude",
    )

    assert adata.n_obs == 5
    assert filtered.n_obs == 4
    assert excluded == {"singleton": 1}
    assert "singleton" in adata.obs["fusemap_celltype"].astype(str).tolist()
    assert "singleton" not in filtered.obs["fusemap_celltype"].astype(str).tolist()


def test_cpu_marker_workflow_writes_notebook_style_workbooks(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    group_a = "Telencephalon projecting excitatory neurons"
    group_b = "Hindbrain neurons/Spinal cord neurons"
    counts = np.asarray(
        [
            [12, 0, 1],
            [11, 0, 1],
            [10, 0, 0],
            [9, 0, 1],
            [0, 12, 1],
            [0, 11, 0],
            [0, 10, 1],
            [0, 9, 0],
        ],
        dtype=np.float32,
    )
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"fusemap_celltype": pd.Categorical([group_a] * 4 + [group_b] * 4)},
            index=[f"cell_{index}" for index in range(len(counts))],
        ),
        var=pd.DataFrame(index=["GeneA", "GeneB", "SharedGene"]),
    )
    input_h5ad = tmp_path / "input.h5ad"
    output_xlsx = tmp_path / "markers.xlsx"
    adata.write_h5ad(input_h5ad)

    exit_code = rank_marker_genes.main(
        [
            str(input_h5ad),
            str(output_xlsx),
            "--backend",
            "scanpy",
        ]
    )

    assert exit_code == 0
    filtered_xlsx, sheet_map_path, summary_path = rank_marker_genes.derived_output_paths(output_xlsx)
    assert output_xlsx.is_file()
    assert filtered_xlsx.is_file()
    assert sheet_map_path.is_file()
    assert summary_path.is_file()

    sheet_map = pd.read_csv(sheet_map_path)
    assert sheet_map["group"].tolist() == [group_b, group_a]
    assert sheet_map["cells"].tolist() == [4, 4]

    workbook = pd.read_excel(output_xlsx, sheet_name=None, index_col=0)
    assert list(workbook) == sheet_map["sheet_name"].tolist()
    assert workbook[sheet_map.iloc[0]["sheet_name"]].iloc[0]["names"] == "GeneB"
    assert workbook[sheet_map.iloc[1]["sheet_name"]].iloc[0]["names"] == "GeneA"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["cells"] == 8
    assert summary["source_cells"] == 8
    assert summary["small_group_policy"] == "error"
    assert summary["excluded_small_groups"] == {}
    assert summary["genes"] == 3
    assert summary["groups"] == 2
    assert summary["backend"] == "scanpy"
    assert summary["ranking_layer"] == "log1p_norm1e4"
