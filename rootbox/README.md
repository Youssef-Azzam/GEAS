# Rootbox Workspace

This is the user-facing workspace for the digital twin build.

The code, raw lake, canonical outputs, and generated reports stay in their existing production locations so the pipeline does not break. `rootbox` adds a clean phase-first layer on top of that implementation.

## Structure

```text
rootbox/
  README.md
  phase_01_ingestion/
    run_phase_01.py
    docs/
      PHASE_01_TECHNICAL_DOSSIER.md
    notebooks/
      phase_01_ingestion_pipeline.ipynb
  phase_02_canonicalization/
    run_phase_02.py
    docs/
      PHASE_02_TECHNICAL_DOSSIER.md
    notebooks/
      phase_02_canonicalization_pipeline.ipynb
  phase_03_bridge_layer/
    run_phase_03.py
    docs/
      PHASE_03_TECHNICAL_DOSSIER.md
    notebooks/
      phase_03_bridge_layer_pipeline.ipynb
```

## What To Run

Phase 1:

```bash
python rootbox/phase_01_ingestion/run_phase_01.py
```

Phase 2:

```bash
python rootbox/phase_02_canonicalization/run_phase_02.py
```

Phase 3:

```bash
python rootbox/phase_03_bridge_layer/run_phase_03.py
```

Notebook walkthroughs:

- `rootbox/phase_01_ingestion/notebooks/phase_01_ingestion_pipeline.ipynb`
- `rootbox/phase_02_canonicalization/notebooks/phase_02_canonicalization_pipeline.ipynb`
- `rootbox/phase_03_bridge_layer/notebooks/phase_03_bridge_layer_pipeline.ipynb`

## Design Choice

The existing directories remain authoritative:

- `raw/` stays the immutable raw lake
- `canonical/` stays the Phase 2 output lake
- `bridge/` stores the Phase 3 integration outputs
- `reports/`, `schema/`, `erds/`, and `data_dictionary/` stay generated output folders
- `src/` stays the production code

`rootbox` is intentionally an execution and learning layer, not a duplicate storage layer.
