# Phase 02 Technical Dossier

## Mission

Phase 02 converts the immutable raw lake into canonical entities that downstream bridge-layer, solver, and validation work can trust.

Current measured state:

| Metric | Value |
|---|---:|
| Quality status | fail |
| Canonical tables written | 47 |
| Critical issues | 1 |
| Warning issues | 0 |
| Phase 03 prerequisites | ready, with 1 known telemetry FK exception carried into Phase 3 |

Key measured outputs:

| Family | Example tables | Measured rows |
|---|---|---:|
| SimBench | `sb_node`, `sb_line`, `sb_transformer` | 105,615 / 34,606 / 686 |
| Optimise Prime | `op_depot`, `op_chargepoint`, `op_vehicle` | 10 / 130 / 703 |
| Optimise Prime telemetry | `op_building_load_measurement`, `op_cp_measurement` | 55,070,181 / 1,146,129,321 |
| UKPN | `ukpn_grid_primary_site`, `ukpn_secondary_site`, `ukpn_secondary_transformer` | 1,242 / 56,309 / 74,712 |
| UKPN operational | `ukpn_grid_transformer_flow_hh` | 18,574,227 |

## Pipeline Map

```mermaid
flowchart LR
    A["raw/simbench"] --> B["SimBench canonicalizer"]
    C["raw/optimise_prime/ws2"] --> D["Optimise Prime canonicalizer"]
    E["raw/ukpn"] --> F["UKPN canonicalizer"]
    B --> G["canonical/simbench/*"]
    D --> H["canonical/optimise_prime/*"]
    F --> I["canonical/ukpn/*"]
    G --> J["schema/canonical_schema.sql"]
    H --> J
    I --> J
    G --> K["erds/canonical_erd_v1.0.dbml"]
    H --> K
    I --> K
    G --> L["reports/canonical_data_quality_v1.0.*"]
    H --> L
    I --> L
```

## Standards And Engineering References

These references matter to Phase 02 because canonicalization is where raw source semantics become engineering semantics.

- UKPN LV supply characteristics: https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.2-supply-characteristics-LVmetered-unmetered-customers/
- UKPN HV and EHV supply characteristics: https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.3-supply-characteristics-for-HV-and-EHV-Points-of-supply/
- UKPN commercial EV connection guidance: https://www.ukpowernetworks.co.uk/low-carbon-technology-commercial/electric-vehicles-cost-time-and-whats-involved
- UKPN Open Data Portal: https://www.ukpowernetworks.co.uk/our-company/open-data-portal
- SimBench official site: https://simbench.de/en/
- SimBench reference paper host: https://simbench.de/

How they shape Phase 02:

1. UKPN voltage classes keep the UKPN canonical tables faithful to actual DNO vocabulary.
2. The commercial EV connection guidance matters because it gives a real UKPN boundary around larger demand support, instead of forcing arbitrary claims.
3. SimBench remains the benchmark electrical graph, not a UKPN feeder truth claim.

## What Phase 02 Produces

### SimBench canonical family

- electrical nodes, lines, transformers, substations
- profile headers and long-form profile values
- measurement and external-net support tables

### Optimise Prime canonical family

- depot, chargepoint, socket, EV, and EV-type dimensions
- building-site and building-device dimensions
- minute telemetry for building loads and charger telemetry
- profiled connection, TOU, flexibility plan, interval, and dispatch tables

### UKPN canonical family

- grid/primary site anchors
- primary transformer static tables
- secondary site anchors and secondary transformer tables
- LTDS circuit, transformer, fault, and true-peak tables
- smart-meter feeder and substation half-hourly tables
- grid transformer flow time series

## Core Algorithms And Deterministic Rules

### 1. Table writing and lineage

Implemented in `CanonicalWriter`.

Rules:

- every canonical table is written to its own parquet dataset directory
- every row carries `raw_source_file`
- table stats are accumulated at write time

### 2. Timestamp normalization

Implemented in `parse_datetime_utc()`.

Rule:

- timestamps are parsed to UTC using mixed-format parsing
- numeric timestamps are interpreted as epoch milliseconds

This was tightened so the Phase 02 run no longer emits mixed-format parsing warnings.

### 3. SimBench canonicalization

Implemented in `write_simbench_tables()`.

Role:

- convert source CSVs into solver-friendly entity tables
- preserve SimBench identifiers and topology semantics
- reshape wide profile data into long-form profile-value tables

This keeps the benchmark electrical graph intact while making it easier for later stages to join and validate.

### 4. Optimise Prime event-log collapse

Implemented through `latest_by_key()` and the `_build_*` functions in `optimise_prime.py`.

Rules:

- event-log entities are collapsed to latest known state per business key
- ordering uses `_raw_event_timestamp_utc`, `_raw_source_file`, and `_raw_source_row`
- dimensions such as depot, chargepoint, EV, and EV type are current-state tables

This is the main semantic jump from raw events to stable entities.

### 5. Chargepoint socket count normalization

Implemented in `_build_chargepoint_type_dimension()`.

Rules:

- numeric socket text is extracted when present
- named values like `One`, `Two`, and `Three` are mapped deterministically
- result is stored as nullable integer

### 6. Optimise Prime telemetry chunking

Implemented in:

- `_write_building_load_measurements()`
- `_write_cp_measurements()`
- Arrow CSV readers for large tables

Rules:

- large telemetry files are processed in chunks
- parquet parts are appended incrementally
- write-time lineage stays attached to each emitted part

That is why the Phase 02 pipeline can materialize billion-row telemetry tables without pretending they are small in-memory tables.

### 7. Stable surrogate IDs

Implemented in `stable_positive_int()`.

Algorithm:

- concatenate input values with `|`
- SHA256 hash the payload
- take the first 15 hex characters
- convert to a positive integer

Used in:

- profiled connection plan IDs
- profiled connection interval IDs
- flexibility dispatch row IDs

### 8. Building world to depot world linkage

Implemented in `_build_building_site_dimension()`.

Rule:

- join `op_depot.power_meter_id` to building-catalog `site_id`

Important limitation:

- this is a depot-to-building-world link
- it is not a depot-to-UKPN-electrical-node link

### 9. UKPN geopoint normalization

Implemented in `_normalize_geopoint_value()`.

Rules:

- if UKPN geopoints arrive as WKB-like point bytes, decode them
- normalize to `latitude,longitude` text
- split into numeric latitude and longitude where applicable

### 10. UKPN primary-site supplementation

Implemented in `_supplement_primary_sites()`.

Rule:

- when LTDS tables reference a primary site not present in the primary-transformer export, create an explicit placeholder row

This is better than silently dropping LTDS references.

### 11. Companion artifact generation

Implemented in `write_companion_artifacts()`.

Outputs:

- SQL schema DDL
- DBML ERD
- canonical entity dictionary
- units and timestamp spec JSON

### 12. Data-quality validation

Implemented in `write_quality_reports()`.

Important fixed number:

- `FULL_SCAN_ROW_THRESHOLD = 1_000_000`

Meaning:

- tables at or below one million rows get full PK/FK scans
- larger tables keep structural checks but skip full expensive FK scans

This is an explicit engineering tradeoff between completeness and run cost.

## Fixed Numbers, Choices, And Assumptions

| Item | Value | Meaning |
|---|---|---|
| Quality full-scan threshold | 1,000,000 rows | Above this, large tables skip full FK scans |
| Canonical time standard | UTC | All timestamp-bearing tables are normalized to UTC |
| Time-resolution policy | 30-minute canonical, 1-minute raw preserved | Defined in config and honored by design |
| UKPN secondary voltage evidence in data | mostly 11 kV to 433 V | Visible in `ukpn_secondary_transformer` |
| UKPN primary evidence in data | mostly 33/11 kV and 66/11 kV, plus some 132/11 kV | Visible in `ukpn_grid_transformer_static` |
| Current depot count | 10 | Measured in `op_depot` |
| Current chargepoint count | 130 | Measured in `op_chargepoint` |
| Current vehicle count | 703 | Measured in `op_vehicle` |

## What Phase 02 Explicitly Does Not Do

1. It does not build the depot-to-UKPN candidate bridge.
2. It does not assign depots onto exact UKPN feeder nodes.
3. It does not run power flow or OPF.
4. It does not introduce the Phase 03 matching heuristics yet.

## Important Limitations Surfaced By Phase 02

1. `op_depot.dno_region` is still null in the current public Optimise Prime ingest.
2. Exact depot geolocation is not present in the current ingested depot dimension.
3. `power_meter_id` links to the building/Panoramic side, not directly to UKPN electrical nodes.
4. The project remains a Level 2 representative twin at this stage.

## Function Glossary

### User-facing scripts

| File | Function | Purpose |
|---|---|---|
| `jobs/canonicalize_all_sources.py` | `main()` | Original Phase 02 job runner |
| `scripts/03_run_phase2.py` | `main()` | Compact Phase 02 CLI summary |
| `rootbox/phase_02_canonicalization/run_phase_02.py` | `main()` | Friendly entrypoint for daily use |

### Orchestration layer

| File | Function | Purpose |
|---|---|---|
| `src/orchestration/phase2.py` | `run_phase2()` | Executes full canonicalization |
| `src/orchestration/phase2.py` | `load_phase2_summary()` | Loads latest reports for notebooks |

### Canonical core

| File | Function / Class | Purpose |
|---|---|---|
| `src/canonical/common.py` | `CanonicalWriter` | Writes parquet datasets and accumulates stats |
| `src/canonical/common.py` | `parse_datetime_utc()` | Normalizes timestamps to UTC |
| `src/canonical/common.py` | `latest_by_key()` | Collapses event streams to latest state |
| `src/canonical/common.py` | `stable_positive_int()` | Builds deterministic positive surrogate IDs |

### SimBench module

| File | Function | Purpose |
|---|---|---|
| `src/canonical/simbench.py` | `write_simbench_tables()` | Emits canonical SimBench families |

### Optimise Prime module

| File | Function | Purpose |
|---|---|---|
| `src/canonical/optimise_prime.py` | `write_optimise_prime_tables()` | Emits all Optimise Prime canonical tables |
| `src/canonical/optimise_prime.py` | `_build_depot_dimension()` | Builds current-state depot table |
| `src/canonical/optimise_prime.py` | `_build_chargepoint_type_dimension()` | Normalizes charger-type metadata |
| `src/canonical/optimise_prime.py` | `_build_chargepoint_dimension()` | Builds current-state chargepoint table |
| `src/canonical/optimise_prime.py` | `_build_vehicle_dimension()` | Builds current-state EV table |
| `src/canonical/optimise_prime.py` | `_build_building_site_dimension()` | Links building sites to depots through meter/site keys |
| `src/canonical/optimise_prime.py` | `_write_building_load_measurements()` | Writes chunked building telemetry |
| `src/canonical/optimise_prime.py` | `_write_cp_measurements()` | Writes chunked charger telemetry |
| `src/canonical/optimise_prime.py` | `_build_profiled_connections_from_files()` | Builds profiled connection plan and interval tables |
| `src/canonical/optimise_prime.py` | `_build_tou_tables()` | Builds TOU plan and interval tables |
| `src/canonical/optimise_prime.py` | `_build_flex_tables()` | Builds planned flexibility headers and intervals |
| `src/canonical/optimise_prime.py` | `_build_flex_dispatch_table()` | Builds flexibility dispatch rows |

### UKPN module

| File | Function | Purpose |
|---|---|---|
| `src/canonical/ukpn.py` | `write_ukpn_tables()` | Emits all UKPN canonical tables |
| `src/canonical/ukpn.py` | `_build_grid_primary_site()` | Builds primary/grid anchor sites |
| `src/canonical/ukpn.py` | `_build_secondary_site()` | Builds secondary anchor sites with geopoint handling |
| `src/canonical/ukpn.py` | `_build_secondary_transformer()` | Builds secondary transformer table |
| `src/canonical/ukpn.py` | `_build_ltds_circuit()` | Builds LTDS circuit table |
| `src/canonical/ukpn.py` | `_build_ltds_transformer_2w()` | Builds LTDS 2-winding transformer table |
| `src/canonical/ukpn.py` | `_build_ltds_transformer_3w()` | Builds LTDS 3-winding transformer table |
| `src/canonical/ukpn.py` | `_build_ltds_true_peak()` | Builds LTDS true peak demand table |
| `src/canonical/ukpn.py` | `_build_ltds_fault_level()` | Builds LTDS fault level table |
| `src/canonical/ukpn.py` | `_build_transformer_flow()` | Builds half-hourly grid transformer flow table |
| `src/canonical/ukpn.py` | `_supplement_primary_sites()` | Adds explicit placeholders for LTDS-only primary references |

### Artifact and quality modules

| File | Function | Purpose |
|---|---|---|
| `src/canonical/artifacts.py` | `write_companion_artifacts()` | Writes DDL, DBML, dictionary, and unit specs |
| `src/canonical/quality.py` | `write_quality_reports()` | Validates canonical outputs and writes reports |

## Libraries Used

| Library | Why It Is Used |
|---|---|
| `pandas` | Dimension building, normalization, and metadata transforms |
| `pyarrow` | High-volume CSV and parquet IO for telemetry tables |
| `json` | Quality reports and run summaries |
| `pathlib` | Stable output and input path management |
| `hashlib` | Deterministic surrogate ID support via shared helper |

## How To Run

Run Phase 02:

```bash
python rootbox/phase_02_canonicalization/run_phase_02.py
```

Load the latest reports without rerunning:

```bash
python rootbox/phase_02_canonicalization/run_phase_02.py --skip-run
```

## Primary Outputs To Inspect

1. `reports/canonical_data_quality_v1.0.md`
2. `reports/canonical_run_summary_v1.0.json`
3. `schema/canonical_schema.sql`
4. `erds/canonical_erd_v1.0.dbml`
5. `data_dictionary/canonical_entities.md`
6. `canonical/simbench/`
7. `canonical/optimise_prime/`
8. `canonical/ukpn/`

## Handoff To Phase 03

Phase 02 is now finished enough to support Phase 03 because the core prerequisite tables are all ready:

- `sb_node`
- `sb_line`
- `sb_transformer`
- `op_depot`
- `op_chargepoint`
- `op_vehicle`
- `ukpn_secondary_site`
- `ukpn_secondary_transformer`

That means the next phase can focus on bridge-layer asset matching instead of still cleaning canonical inputs.
