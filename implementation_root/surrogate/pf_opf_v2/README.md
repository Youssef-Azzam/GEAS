# PF/OPF Surrogate V2 Helpers

This package supports the notebook
`notebooks/30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.ipynb`.

It is built for the UKPN/LPN-anchored representative LV digital-twin thesis
workflow. It trains on completed PF surrogate batches only and treats the data
as representative synthetic LV evidence, not hidden UKPN cable truth.

Main responsibilities:

- Discover completed `pf_surrogate_v2*` PF label roots without reading active
  writer outputs.
- Build a live registry with manifest, schema, row-count, class-distribution,
  worker, and hash metadata.
- Audit schemas, duplicate keys, missing valid targets, and expected row counts.
- Enforce leakage-safe feature and target policies.
- Build area-held-out splits by `secondary_area_id`.
- Produce EDA tables and matplotlib figures.
- Train graph-summary tabular baselines.
- Build PyTorch Geometric graph objects and train the selected multi-head PF
  architectures when `torch` and `torch_geometric` are available:
  `GraphMLPBaseline`, `EdgeMPNN_MultiTask`, `GINE_MultiTask`,
  `GraphSAGE_MultiTask`, `GATv2_MultiTask`, `PNA_MultiTask_PFNet`,
  `RadialTypedPNA_PFNet`, and `GraphGPS_PFNet_Fallback`.
- Detect OPF-proxy tables and skip OPF training with explicit reasons when they
  are not present.

Critical claims:

- `pf_detail_mode=critical` supports critical-state/stress-boundary surrogate
  experiments. It is not enough for full time-slice PF surrogate claims.
- OPF proxy outputs are EV curtailment/maximum-served proxy labels, not full
  AC OPF truth.
- Scenario metadata and boundary-target columns are for sampling/evaluation,
  not default model input tensors.
