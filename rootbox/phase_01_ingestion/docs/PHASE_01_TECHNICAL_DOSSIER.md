# Phase 01 Technical Dossier

## Mission

Phase 01 turns the project into a controlled raw-data lake with measured provenance, schema capture, manifesting, and reproducible validation.

Current measured state:

| Metric | Value |
|---|---:|
| Status | PASS |
| Expected files | 988 |
| Raw files present | 988 |
| Manifest entries | 988 |
| Schema registry entries | 988 |
| Verified checksums | 988 |
| Total data volume | 143.85 GB |
| Optimise Prime files | 952 |
| SimBench files | 17 |
| UKPN files | 19 |

## Pipeline Map

```mermaid
flowchart LR
    A["External source systems"] --> B["Raw acquisition / copy"]
    B --> C["Raw lake layout under raw/"]
    C --> D["Schema registry builder"]
    C --> E["Manifest scanner"]
    C --> F["Checksum + row-count validation"]
    D --> G["schema_registry.json"]
    E --> H["raw_data_manifest.csv"]
    F --> I["ingestion_validation_report.json/.md"]
    G --> J["PHASE_1_IMPLEMENTATION_COMPLETE.md"]
    H --> J
    I --> J
```

## What Phase 01 Does

1. Verifies that the upstream source roots exist.
2. Creates the raw lake layout under `raw/`.
3. Acquires or refreshes the three source families when requested.
4. Fingerprints every supported raw file.
5. Scans the raw lake into a manifest with row counts and lineage.
6. Builds a measured ingestion report instead of relying on hand-written completion claims.
7. Writes phase status summaries for human review.

## Standards And Reference Context

These references shape the Phase 01 governance and source semantics:

- UKPN Open Data Portal: https://www.ukpowernetworks.co.uk/our-company/open-data-portal
- UKPN data marketplace: https://ukpowernetworks.opendatasoft.com/
- UKPN LV supply characteristics: https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.2-supply-characteristics-LVmetered-unmetered-customers/
- UKPN HV and EHV supply characteristics: https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.3-supply-characteristics-for-HV-and-EHV-Points-of-supply/
- UKPN commercial EV connection guidance: https://www.ukpowernetworks.co.uk/low-carbon-technology-commercial/electric-vehicles-cost-time-and-whats-involved
- SimBench official site: https://simbench.de/en/

Why they matter in Phase 01:

- They define the authoritative public source endpoints.
- They anchor the voltage and connection vocabulary used later in canonicalization and matching.
- They keep the project honest about UKPN being a real DNO context layer, not a synthetic proxy.

## Production Paths

| Path | Role |
|---|---|
| `raw/` | Immutable raw lake |
| `raw/optimise_prime/ws2/` | Optimise Prime raw release snapshot |
| `raw/simbench/` | SimBench raw benchmark snapshot |
| `raw/ukpn/` | UKPN public-data snapshot |
| `raw_data_manifest.csv` | File-level manifest |
| `schema_registry.json` | Per-file schema fingerprints |
| `ingestion_validation_report.json` | Machine-readable validation report |
| `ingestion_validation_report.md` | Human-readable validation report |
| `PHASE_1_IMPLEMENTATION_COMPLETE.md` | Phase summary for handoff |

## Algorithms And Processing Rules

### 1. Source acquisition

Implemented in:

- `SimBenchAcquirer`
- `OptimisePrimeAcquirer`
- `UKPNAcquirer`

Primary behavior:

- copy source artifacts into the raw lake
- preserve source-family separation
- avoid silent mutation when files already match expected copies
- register each file in the storage layout expected by downstream scripts

This phase treats acquisition as a controlled copy and registration problem, not a transformation problem.

### 2. Schema fingerprinting

Implemented in `build_schema_registry()`.

Core logic:

- iterate supported raw files
- inspect columns and inferred types
- store per-file metadata, row counts, raw relative path, and format

Supported formats in validation:

- `.csv`
- `.parquet`
- `.geojson`

### 3. Manifest scanning

Implemented in `scan_raw_lake()`.

Core logic:

- walk the raw lake
- infer source family and dataset name from relative path
- attach checksum, row count, schema fingerprint, and access metadata
- write a flat manifest for reproducibility and auditing

### 4. Row counting

Implemented by format-specific counters:

- CSV row count
- Parquet row count
- GeoJSON feature count

This is intentionally format-aware instead of using one generic line counter.

### 5. Validation report

Implemented in `build_ingestion_report()`.

The report checks:

- required files exist
- manifest is unique and complete
- schema registry is populated
- checksums validate
- raw storage layout is present
- tracked scripts are reproducible in repo state

### 6. Phase status synthesis

Implemented in `write_phase1_status_files()`.

This step converts the measured JSON report into:

- a markdown status memo
- a compact text summary

That is important because it means the phase completion claim is generated from evidence, not manually written.

## Fixed Numbers, Defaults, And Non-Obvious Choices

| Item | Value | Where It Comes From | Why It Matters |
|---|---|---|---|
| Supported validation suffixes | `.csv`, `.parquet`, `.geojson` | `ingestion_report_builder.py` | Defines the raw file universe |
| Snapshot timestamp format | ISO8601 UTC | `Config._get_snapshot_date()` | Makes snapshots comparable and machine-safe |
| Canonical time standard declared here | 30-minute canonical, 1-minute raw preserved | `Config.unit_standards` | Phase 01 freezes the time-governance choice |
| Power unit standard declared here | kW active, kvar reactive, kWh energy | `Config.unit_standards` | Prevents later unit drift |
| Data sensitivity classes | public benchmark, public utility, project internal | `Config.access_matrix` | Sets governance boundary for later phases |
| Current measured source volumes | 142.66 GB OP, 0.10 GB SimBench, 1.09 GB UKPN | `ingestion_validation_report.md` | Confirms scale and operational cost |

## Assumptions

1. The raw lake is authoritative for Phase 01 outputs.
2. Raw files are not edited in place by Phase 01 logic.
3. Phase 01 is allowed to regenerate manifests and reports repeatedly.
4. Upstream portal and source identifiers are stable enough to support deterministic pathing.

## What Phase 01 Explicitly Does Not Do

1. It does not canonicalize business entities.
2. It does not infer depot-to-grid mappings.
3. It does not perform electrical simulation.
4. It does not claim any feeder-level truth beyond raw-source custody.

## Function Glossary

### User-facing scripts

| File | Function / Class | Purpose |
|---|---|---|
| `scripts/01_acquire_sources.py` | `main()` | CLI for acquisition plus validation rebuild |
| `scripts/02_generate_manifests.py` | `main()` | Rebuild manifest and reports without acquisition |
| `rootbox/phase_01_ingestion/run_phase_01.py` | `main()` | Friendly Phase 01 entrypoint for daily use |

### Orchestration layer

| File | Function | Purpose |
|---|---|---|
| `src/orchestration/phase1.py` | `run_phase1()` | Orchestrates optional acquisition plus artifact rebuild |
| `src/orchestration/phase1.py` | `build_phase1_artifacts()` | Rebuilds schema registry, manifest, and reports |
| `src/orchestration/phase1.py` | `load_phase1_inventory()` | Loads latest JSON artifacts for notebooks |

### Acquisition layer

| File | Function / Class | Purpose |
|---|---|---|
| `src/acquisition/sources.py` | `SimBenchAcquirer` | Acquires SimBench source files |
| `src/acquisition/sources.py` | `OptimisePrimeAcquirer` | Acquires Optimise Prime files |
| `src/acquisition/sources.py` | `UKPNAcquirer` | Acquires UKPN portal files |
| `src/acquisition/storage.py` | `RawLakeStorage` | Creates and manages raw-lake directory layout |
| `src/acquisition/manifest.py` | `scan_raw_lake()` | Scans raw lake into manifest entries |
| `src/acquisition/manifest.py` | `write_manifest()` | Writes `raw_data_manifest.csv` |

### Validation layer

| File | Function | Purpose |
|---|---|---|
| `src/validation/schema_registry_builder.py` | `build_schema_registry()` | Creates `schema_registry.json` from raw files |
| `src/validation/ingestion_report_builder.py` | `build_ingestion_report()` | Computes measured ingestion status |
| `src/validation/ingestion_report_builder.py` | `write_ingestion_report()` | Writes markdown and JSON validation reports |
| `src/validation/phase1_status_builder.py` | `write_phase1_status_files()` | Writes human handoff summaries |

## Libraries Used

| Library | Why It Is Used |
|---|---|
| `pathlib` | Stable filesystem path management |
| `pandas` | CSV/metadata handling and tabular summaries |
| `pyarrow` | Parquet inspection and schema-aware counting |
| `click` | Phase 01 CLI flags |
| `json` | Machine-readable artifacts |
| `hashlib` | Checksums and deterministic fingerprints |
| `dotenv` | Externalized environment configuration |

## How To Run

Refresh Phase 01 artifacts only:

```bash
python rootbox/phase_01_ingestion/run_phase_01.py
```

Re-acquire all sources and rebuild reports:

```bash
python rootbox/phase_01_ingestion/run_phase_01.py --acquire
```

Limit acquisition to one source family:

```bash
python rootbox/phase_01_ingestion/run_phase_01.py --acquire --ukpn
```

## Outputs You Should Inspect

1. `ingestion_validation_report.md`
2. `PHASE_1_IMPLEMENTATION_COMPLETE.md`
3. `raw_data_manifest.csv`
4. `schema_registry.json`

## Handoff To Phase 02

Phase 01 is complete when:

- raw inventory is fully reconciled
- schema registry exists for all supported raw files
- manifest paths are unique
- checksums pass
- the phase status file says Phase 01 is ready for canonicalization

That handoff is now real in this repo.
