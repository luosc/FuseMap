# Spatial-enabled FuseMap Tutorial-I rerun

This is the primary author-tutorial run. It switches the FuseMap import to the
canonical workspace checkout, where adjacency-dependent
spatial embeddings, spatial reconstruction, spatial discriminator losses,
spatial balancing weights, and spatial embedding exports are enabled.

Source provenance at launch was workspace commit `523a629`, based on the
authors' current `wanglab-broad/FuseMap` `main` commit `f182413`. The training
code delta is limited to removing four deprecated PyTorch scheduler `verbose`
arguments; spatial integration, model, loss, graph, and hyperparameter code is
otherwise the authors' upstream implementation.

The completed `20260805_hailing_well06_well07_to_A3_0728a_tutorial1` run is
retained as a supplemental expression-only/no-spatial control. It is not the
primary Tutorial-I result, and the comparison must disclose all implementation
and default-parameter differences rather than calling it a strict one-variable
ablation.

The runner refuses to start when its spatial-branch audit fails. A completed
integration must contain both `ad_celltype_embedding.h5ad` and
`ad_tissueregion_embedding.h5ad`, together with the single and spatial latent
embedding pickle files.

The smoke run completed on 2026-08-09. It produced matching `18,727 x 64`
single-cell and spatial embeddings, spatial balancing weights, both FuseMap
model stages, and NNTransfer predictions for 9,831 retained A3 smoke cells.
The integration manifest and transfer metrics are under:

```text
/data1/projectome/fusemap/20260809_hailing_well06_well07_to_A3_0728a_spatial_tutorial1/reports/integration_smoke.manifest.json
/data1/projectome/fusemap/20260809_hailing_well06_well07_to_A3_0728a_spatial_tutorial1/label_transfer/smoke/metrics.json
```

Upstream FuseMap trains on one `torch.device` and does not implement
`DataParallel`, distributed data parallel, or distributed graph sampling.
`run_pipeline.sh` therefore defaults to one selected GPU. Setting
`CUDA_VISIBLE_DEVICES` to multiple devices makes them visible but does not
parallelize this workflow.

Run a bounded smoke test:

```bash
bash run_pipeline.sh smoke
```

The full rerun is intentionally a separate command because it retrains both
FuseMap stages on all cells. It also runs the full output validator:

```bash
bash run_pipeline.sh full
```
