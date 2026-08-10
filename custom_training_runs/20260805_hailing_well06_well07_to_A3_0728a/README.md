# Hailing well06/well07 to A3 0728a FuseMap run

This run follows the author-approved [Tutorial I](https://fusemap.readthedocs.io/en/latest/notebooks/1_spatial_integration_imaging.html): jointly integrate two labeled Hailing reference slices and the unlabeled A3 query, then train the tutorial's `NNTransfer` classifier on annotated reference embeddings and predict A3.

## Fixed roots

- Working outputs: `/data1/projectome/fusemap/20260805_hailing_well06_well07_to_A3_0728a_tutorial1`
- Reproducible code and configuration: this directory
- Shared validated delivery: `/stanley/WangLab/yiming/Hailing_well6n7_data/FuseMap_well06_well07_to_A3_0728a_tutorial1`

The sample order is `well06`, `well07`, `A3_0728a`, corresponding to FuseMap batches `sample0`, `sample1`, and `sample2`. The primary reference label is `Main_molecular_cell_type`; `Unannotated` reference cells take part in integration but are excluded from classifier training. Existing A3 Harmony/scVI/Leiden labels are deliberately omitted from the query training surface.

## Execution

```bash
./run_pipeline.sh
```

The launcher exposes GPUs 0-3 because the provided author fork selects logical `cuda:3`. It applies one in-memory compatibility shim for the `verbose` argument removed from newer PyTorch `ReduceLROnPlateau`; no author source file is edited.

Each integration stage writes a manifest under the working `reports/` directory. NNTransfer outputs include held-out metrics, classifier weights, A3 predictions, an embedding-only labeled H5AD, and a labeled copy of the prepared A3 query.
