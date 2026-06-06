# Full Project Data Walkthrough

Captured from `<PROJECT_ROOT>` on 2026-04-20.

This file is a single-place walkthrough of how data is supposed to move from the external source snapshot at:

`<PROJECT_WORKSPACE_ROOT>/grid-ev-advisory\data`

through ingestion, canonicalization, identity resolution, UKPN and SimBench bridging, scenario generation, solver execution, and finally into the current dashboard payload.

## 1. What this file is documenting

This document answers five questions:

1. Where the source data starts.
2. Which code files read it.v
3. How the tables are transformed mathematically and algorithmically.
4. Which files are created at each step and where they live.
5. What the dashboard is currently showing and what assumptions were made to get there.

## 2. Important current-state note

The codebase still contains the downstream artifacts needed for the current dashboard:

- `canonical/...`
- `bridge/...`
- `bridge/integration/...`
- `scenarios/...`
- `solver/outputs/phase4_mvp_v3/...`
- `dashboard/public/data/phase1/dashboard_bundle/...`

But the repo currently does **not** contain a physical `raw/` directory in this checkout, even though the acquisition and canonicalization code expects one under:

- `<PROJECT_ROOT>\raw`

So there are really two truths at once:

- The **intended reproducible pipeline** starts from the external source snapshot and copies into `raw/`.
- The **currently available workspace artifacts** begin at the canonical, bridge, scenario, solver, and dashboard outputs that are already present.

The Phase 1 validation report shows that when ingestion was run, it validated:

- `988` expected files
- `988` raw files present
- `988` manifest entries
- `988` schema registry entries
- `988` checksum verifications passed
- `0` checksum failures
- `154,463,023,098` total bytes

Those counts come from:

- `ingestion_validation_report.json`
- `raw_data_manifest.csv`
- `schema_registry.json`

## 3. The actual live pipeline used by the current dashboard

The current dashboard is fed by a **hybrid** pipeline, not by one single script.

```text
External source snapshot
  <PROJECT_WORKSPACE_ROOT>/grid-ev-advisory\data
    -> acquisition code expects copy into raw/
    -> canonical tables in canonical/
    -> bridge integration parquet tables in bridge/integration/
    -> v2/v3 bridge CSVs in bridge/
    -> scenario manifest and injections in scenarios/ + scenario_factory/
    -> pandapower solver outputs in solver/outputs/phase4_mvp_v3/
    -> dashboard bundle JSON in dashboard/public/data/phase1/dashboard_bundle/
```

The key hybrid fact is:

- `src/bridge/phase3.py` still matters because it creates `bridge/integration/int_depot_background_load_1m`, and Stage 4 uses that for background load shapes.
- The current presentation flow for depot identity, UKPN mapping, SimBench archetype selection, and injection-node placement comes from the newer `v2` and `v3` scripts in `scripts/`.

## 4. High-level step map

| Stage | Main code | Reads | Writes |
| --- | --- | --- | --- |
| 0. Acquisition | `src/acquisition/sources.py` | External source snapshot | `raw/...`, `raw_data_manifest.csv` |
| 1. Validation | `src/validation/schema_registry_builder.py`, `src/validation/ingestion_report_builder.py` | `raw/...`, manifest | `schema_registry.json`, `ingestion_validation_report.json`, `ingestion_validation_report.md` |
| 2. Canonicalization | `src/canonical/*.py` | `raw/...` | `canonical/simbench/...`, `canonical/optimise_prime/...`, `canonical/ukpn/...` |
| 3A. Integration bridge | `src/bridge/phase3.py` | canonical tables | `bridge/integration/...`, `reports/phase3_bridge_validation_v1.0.json` |
| 3B. WS2 identity rebuild | `scripts/ws2_identity_rebuild_v2.py` | raw WS2 + canonical summaries | `canonical/optimise_prime/op_depot_identity_profile_v2.csv`, `canonical/optimise_prime/op_site_profile_v2.csv` |
| 3C. Depot identity crosswalk | `scripts/depot_identity_crosswalk_v2.py` | v2 identity profiles + canonical OP tables | `bridge/depot_identity_crosswalk_final_v2.csv` |
| 3D. Depot to UKPN bridge | `scripts/depot_to_ukpn_bridge_v2.py` | crosswalk + canonical UKPN tables | `bridge/depot_to_ukpn_final_v2.csv` |
| 3E. UKPN to SimBench realization | `scripts/phase3_simbench_realization_v3.py` | canonical SimBench + v2 bridge CSVs | `bridge/depot_to_simbench_node_final_v3.csv` and companion CSVs |
| 4. Scenario building | `scenario_factory/*.py` | v3 node placement + integration background load + canonical EV profiles | `scenarios/scenario_manifest_v3.csv` |
| 5. Solver | `solver/run_phase4_mvp_v3.py` | scenario manifest + injections + raw SimBench | `solver/outputs/phase4_mvp_v3/...` |
| 6. Dashboard payload | `dashboard/build_dashboard_payload_v3_presentation.py` | bridge CSVs + scenarios + solver outputs + WS2 telemetry | `dashboard/public/data/phase1/dashboard_bundle/...` |

## 5. Stage 0: Source data and acquisition

### Source root

The configured external source root is in `src/config.py`:

- `<PROJECT_WORKSPACE_ROOT>/grid-ev-advisory\data`

Key external subfolders:

- `1- OptimizePrime\WS2`
- `2- SimBench\1-complete_data-mixed-all-0-sw`
- `3- UKPN`

### Code files used

- `src/config.py`
- `src/acquisition/sources.py`
- `src/acquisition/checksums.py`
- `src/acquisition/manifest.py`
- `src/orchestration/phase1.py`

### Intended raw-lake layout created by acquisition

```text
raw/
  optimise_prime/ws2/*.csv
  simbench/1-complete_data-mixed-all/*.csv
  ukpn/
    grid_and_primary_sites/*
    secondary_sites/*
    smart_meter_lv_feeder/*
    smart_meter_substation/*
    grid_transformer_flow_hh/*
    grid_transformer_flow_monthly/*
    ltds_circuit/*
    ltds_transformer_2w/*
    ltds_transformer_3w/*
    ltds_true_peak_demand/*
    ltds_fault_level_3ph/*
```

### What acquisition actually does

#### Optimise Prime

`OptimisePrimeAcquirer.acquire_ws2_tables()` recursively copies every `*.csv` from:

- `<PROJECT_WORKSPACE_ROOT>/grid-ev-advisory\data\1- OptimizePrime\WS2`

into:

- `raw/optimise_prime/ws2/`

Each copied file gets a manifest entry with checksum, row count, file size, and provenance.

#### SimBench

`SimBenchAcquirer.acquire_feeders()` copies every CSV from:

- `...\2- SimBench\1-complete_data-mixed-all-0-sw`

into:

- `raw/simbench/1-complete_data-mixed-all/`

#### UKPN

`UKPNAcquirer.acquire_portal_datasets()` copies the UKPN portal files into `raw/ukpn/...` and rejects incomplete artifacts. The completeness checks are:

- parquet must open with Arrow
- CSV must not contain NUL bytes
- GeoJSON must parse as JSON

### Files created

- `raw_data_manifest.csv`
- `schema_registry.json`
- `ingestion_validation_report.json`
- `ingestion_validation_report.md`

## 6. Stage 1: Manifest, schema registry, and validation

### Code files used

- `src/validation/schema_registry_builder.py`
- `src/validation/schema_fingerprint.py`
- `src/validation/ingestion_report_builder.py`

### Core validation logic

For every supported raw file (`.csv`, `.parquet`, `.geojson`), the pipeline records:

- checksum
- row count
- schema fingerprint
- file size
- raw relative path

The validation report checks:

- manifest row count versus actual raw file count
- manifest path uniqueness
- manifest path equality with actual raw paths
- schema registry equality with raw paths
- checksum re-verification against the stored checksum
- presence of all expected UKPN files
- git tracking of `raw_data_manifest.csv`

### Current measured state

- `ingestion_validation_report.json` shows `988` files expected and verified.
- `schema_registry.json` shows `988` entries.
- `raw_data_manifest.csv` shows `988` manifest rows.

## 7. Stage 2: Canonicalization

Canonicalization standardizes all three source families into parquet datasets under:

- `canonical/simbench/`
- `canonical/optimise_prime/`
- `canonical/ukpn/`

Current run summary:

- `reports/canonical_run_summary_v1.0.json`: `50` canonical tables written
- `reports/canonical_data_quality_v1.0.json`: overall status `fail` with `3` critical foreign-key issues

The first critical issues reported are:

- `op_cp_measurement.evse_serialnumber` not fully resolving to `op_chargepoint.evse_serialnumber`
- `op_flex_plan.depot_id` not fully resolving to `op_depot.depot_id`
- `op_flex_dispatch.depot_id` not fully resolving to `op_depot.depot_id`

### 7.1 Canonical SimBench

#### Code used

- `src/canonical/simbench.py`

#### Inputs used

- `raw/simbench/1-complete_data-mixed-all/*.csv`

#### Main transformations

- column normalization and renaming into `sb_*` table names
- explicit foreign-key structure between buses, lines, transformers, substations, and coordinates
- profile tables converted from wide format to long time series

Important time parser:

```text
SIMBENCH_TIME_FORMAT = "%d.%m.%Y %H:%M"
```

Important reshaping logic:

- `LoadProfile.csv` is split into:
  - `sb_load_profile`
  - `sb_load_profile_value`
- wide `p` and `q` time-series columns become long rows keyed by `(profile_id, ts)`

#### Canonical SimBench tables created

- `sb_substation`
- `sb_coordinates`
- `sb_node`
- `sb_line_type`
- `sb_line`
- `sb_transformer_type`
- `sb_transformer`
- `sb_load`
- `sb_power_plant`
- `sb_res`
- `sb_measurement`
- `sb_external_net`
- `sb_load_profile`
- `sb_load_profile_value`
- `sb_powerplant_profile`
- `sb_powerplant_profile_value`
- `sb_res_profile`
- `sb_res_profile_value`

Each one is written as a parquet dataset directory under `canonical/simbench/<table_name>/`.

### 7.2 Canonical Optimise Prime

#### Code used

- `src/canonical/optimise_prime.py`
- `src/canonical/common.py`

#### Inputs used

- `raw/optimise_prime/ws2/depots_*.csv`
- `raw/optimise_prime/ws2/chargepoints_*.csv`
- `raw/optimise_prime/ws2/cptypes_*.csv`
- `raw/optimise_prime/ws2/evehicles_*.csv`
- `raw/optimise_prime/ws2/evtypes_*.csv`
- `raw/optimise_prime/ws2/time_of_use_throttlling_*.csv`
- `raw/optimise_prime/ws2/planned_flexibility_events_*.csv`
- `raw/optimise_prime/ws2/flexibility_dispatches_*.csv`
- `raw/optimise_prime/ws2/building_catalog_*.csv`
- `raw/optimise_prime/ws2/ev_detail_by_site.csv`
- `raw/optimise_prime/ws2/cp_counts.csv`
- `raw/optimise_prime/ws2/load_profiles_dataset.csv`

#### Core event-snapshot rule

Most WS2 dimensions are built from event streams with:

```text
latest_by_key(key, [_raw_event_timestamp_utc, _raw_source_file, _raw_source_row])
```

Then rows marked deleted are dropped.

#### Important mathematical and structural rules

##### Depot dimension

`op_depot` keeps the latest depot event per `id` and filters:

```text
is_deleted == False
```

##### Chargepoint type normalization

Socket count is derived from either:

- a trailing integer in the text
- or a named word mapping

```text
"One" -> 1
"Two" -> 2
"Three" -> 3
```

##### Chargepoint socket normalization

`op_chargepoint_socket` is built from distinct `(chargepoint_id, socket_id)` pairs, and `socket_ordinal` is extracted from the socket id text.

##### Vehicle normalization

Vehicle registration month is parsed with:

```text
format = "%m/%Y"
```

##### Building site classification

This is a key data-modeling decision.

```text
has_mains = panel_name/device_category contains "mains"
has_building_total = device_name/device_description contains "building total"
has_ev_signal = device_name/panel_name/device_description contains "ev"
has_ev_only_pattern = has_ev_signal and not has_mains and not has_building_total

site_role_classification =
  "auxiliary_ev_site" if has_ev_only_pattern
  "main_building_site" if has_mains or has_building_total
  "ambiguous" otherwise
```

The `linked_depot_id` is inferred where the depot `power_meter_id` equals the building `site_id`.

##### Telemetry

- building telemetry is streamed into `op_building_load_measurement`
- charge-point telemetry is streamed into `op_cp_measurement`

##### Deterministic fallback IDs

When source IDs are missing in profiled-connection and flexibility tables, `stable_positive_int(...)` generates a deterministic positive integer from a SHA256 digest prefix.

#### Canonical Optimise Prime tables created

- `op_depot`
- `op_chargepoint_type`
- `op_chargepoint`
- `op_chargepoint_socket`
- `op_ev_type`
- `op_vehicle`
- `op_site_vehicle_summary`
- `op_site_cp_summary`
- `op_site_load_profile_summary`
- `op_building_site`
- `op_building_device`
- `op_building_load_measurement`
- `op_cp_measurement`
- `op_profiled_connection_plan`
- `op_profiled_connection_interval`
- `op_tou_tariff_plan`
- `op_tou_throttle_interval`
- `op_flex_plan`
- `op_flex_interval`
- `op_flex_dispatch`

Each one is written under `canonical/optimise_prime/<table_name>/`.

### 7.3 Canonical UKPN

#### Code used

- `src/canonical/ukpn.py`

#### Inputs used

- `raw/ukpn/grid_and_primary_sites/ukpn-primary-transformers.csv`
- `raw/ukpn/secondary_sites/ukpn-secondary-site-transformers.parquet`
- `raw/ukpn/smart_meter_lv_feeder/ukpn-smart-meter-consumption-lv-feeder.parquet`
- `raw/ukpn/smart_meter_substation/ukpn-smart-meter-consumption-substation.parquet`
- LTDS files under `raw/ukpn/ltds_*/*`
- half-hourly flow under `raw/ukpn/grid_transformer_flow_hh/*`

#### Main transformations

##### Primary sites

`ukpn_grid_primary_site` groups the transformer file by `Site Functional Location` and computes:

```text
transratingsummer_mva = max(ONAN Rating (kVA)) / 1000
transratingwinter_mva = max(ONAN Rating (kVA)) / 1000
reversepower = max(parsed Reverse Power Capability percentage)
```

##### Secondary sites

Secondary-site latitude and longitude come from:

1. explicit `latitude` / `longitude` if present
2. parsed `geopoint`
3. smart-meter substation geopoint fallback

##### Primary-site supplementation

If LTDS tables reference a primary site not found in the primary-transformer CSV, `_supplement_primary_sites(...)` creates placeholder site rows so foreign-key structure is preserved.

#### Canonical UKPN tables created

- `ukpn_grid_primary_site`
- `ukpn_grid_transformer_static`
- `ukpn_secondary_site`
- `ukpn_secondary_transformer`
- `ukpn_ltds_circuit`
- `ukpn_ltds_transformer_2w`
- `ukpn_ltds_transformer_3w`
- `ukpn_ltds_true_peak_demand`
- `ukpn_ltds_fault_level_3ph`
- `ukpn_smart_meter_lv_feeder_hh`
- `ukpn_smart_meter_substation_hh`
- `ukpn_grid_transformer_flow_hh`

Each one is written under `canonical/ukpn/<table_name>/`.

## 8. Stage 3A: Integration bridge parquet layer

This older bridge layer still matters because Stage 4 uses its background-load output.

### Code used

- `src/bridge/phase3.py`

### Inputs used

- canonical Optimise Prime tables
- canonical UKPN tables
- canonical SimBench tables

### Important formulas

#### Depot demand estimate

```text
estimated_required_kva =
  max(
    connection_point_kva,
    (peak_building_kw + total_chargepoint_rating_kw) / 0.95
  )
```

#### Evidence strength

```text
evidence_strength_score = 0.2 + 0.16 * evidence_field_count
```

`evidence_field_count` is the count of available evidence fields such as connection point, building site, building peak, chargepoints, and power meter.

#### Candidate confidence

```text
confidence =
  0.25 * distance_score
  + 0.10 * region_score
  + 0.15 * voltage_score
  + 0.25 * capacity_score
  + 0.10 * demand_size_score
  + 0.10 * candidate_data_score
  + 0.05 * evidence_score
  - penalties
```

Important penalties include:

- `+0.08` if missing `connection_point_kva`
- `+0.08` if no building site
- `+0.05` if candidate has no geo
- `+0.20` if depot has no geo
- `+0.20` for secondary candidate when required kVA is too large
- `+0.08` for primary candidate when demand is too small

#### Socket inheritance rule

Socket-to-node assignment is inherited only when all three are true:

- `review_required == False`
- `confidence >= 0.68`
- `chargepoint_count <= 12`

#### Non-EV load allocation

Non-EV load is allocated to SimBench loads by normalized weight:

```text
allocation_weight_i = basis_value_i / sum(basis_value)
```

where:

```text
basis_value = s_r_mva fallback abs(p_load_mw)
```

#### Background-load conversion

From building telemetry:

```text
background_power_kw = power_w / 1000
background_energy_kwh = energy_wh / 1000
```

### Files created

Under `bridge/integration/`:

- `int_depot_candidate_assignment`
- `int_ukpn_secondary_to_sb_substation`
- `int_op_depot_to_sb_node`
- `int_op_socket_to_sb_node`
- `int_non_ev_load_allocation`
- `int_depot_background_load_1m`

Current bridge validation summary from:

- `reports/phase3_bridge_validation_v1.0.json`

Current values:

- `9` depots
- `9` matched depots
- `8` secondary assignments
- `1` primary assignment
- `1,112` non-EV load allocation rows
- `54,932,689` background-load rows

## 9. Stage 3B: WS2 identity rebuild

This stage creates a cleaner identity layer for depots and building sites.

### Code used

- `scripts/ws2_identity_rebuild_v2.py`

### Inputs used

- `reports/ws2_raw_file_manifest_v2.csv`
- raw WS2 event files matching:
  - `depots*.csv`
  - `chargepoints*.csv`
  - `cptypes*.csv`
  - `evehicles*.csv`
  - `evtypes*.csv`
  - `building_catalog*.csv`
  - `brand_a_poslog_gp*.csv`
  - `brand_a_charging*.csv`
  - `brand_a_consumption*.csv`
  - `brand_b_measures*.csv`
- summary tables:
  - `raw/optimise_prime/ws2/ev_detail_by_site.csv`
  - `raw/optimise_prime/ws2/cp_counts.csv`
  - `raw/optimise_prime/ws2/load_profiles_dataset.csv`

### Important logic

- builds latest active depot snapshot
- builds latest chargepoint-type snapshot
- builds latest vehicle snapshot
- builds quarantine list for vehicles whose latest record lost a depot id
- classifies site roles using the building catalog
- injects manual coordinate seeds for the 9 named depots

### Files created

- `canonical/optimise_prime/op_depot_identity_profile_v2.csv`
- `canonical/optimise_prime/op_site_profile_v2.csv`
- `reports/unassigned_vehicle_quarantine_report_v2.md`
- `reports/site_role_classification_v2.md`
- `notebooks/02_ws2_identity_rebuild_v2.ipynb`

The raw WS2 manifest currently present has:

- `reports/ws2_raw_file_manifest_v2.csv`: `941` rows

## 10. Stage 3C: Depot-name to depot-id identity crosswalk

This is where the summary tables keyed by depot name are matched to the event-based depot ids.

### Code used

- `scripts/depot_identity_crosswalk_v2.py`

### Inputs used

- `canonical/optimise_prime/op_depot_identity_profile_v2.csv`
- `canonical/optimise_prime/op_site_profile_v2.csv`
- `canonical/optimise_prime/op_site_vehicle_summary`
- `canonical/optimise_prime/op_site_cp_summary`
- `canonical/optimise_prime/op_site_load_profile_summary`
- `canonical/optimise_prime/op_chargepoint`
- `canonical/optimise_prime/op_chargepoint_type`
- `raw/optimise_prime/ws2/depot_load.csv`

### Name layer and depot layer

The script constructs two tables:

- a **name layer** keyed by depot names from the summary files
- a **depot layer** keyed by Optimise Prime depot ids from event streams and chargepoint rollups

### Similarity functions

Two similarity functions are used repeatedly:

```text
bounded_similarity(a, b) = max(0, 1 - |a - b| / max(|a|, |b|, 1))
log_similarity(a, b) = bounded_similarity(log1p(a), log1p(b))
```

### Weighted score

The component weights are:

```text
chargepoint_count_similarity      0.20
charger_inventory_similarity      0.15
total_chargepoint_kw_similarity   0.15
vehicle_count_similarity          0.10
connection_point_kva_plausibility 0.08
site_role_plausibility            0.05
hub_scale_plausibility            0.17
ev_detail_similarity              0.05
uniqueness_score                  0.05
```

### Assignment algorithm

The script scores every `(depot_name, depot_id)` pair, then solves a **global one-to-one assignment** with the Hungarian algorithm:

```text
scipy.optimize.linear_sum_assignment
```

This is important because the final assignment is not greedy row-by-row. It is optimized across all depots simultaneously.

### Confidence penalties

After the raw weighted score is selected, confidence is penalized if:

- `raw_top_margin < 0.03`: subtract `0.12`
- `0.03 <= raw_top_margin < 0.08`: subtract `0.06`
- selected rank `> 1`: subtract `0.08`
- inventory is not exact: subtract `0.03`

Review is forced when any of these are true:

- `confidence < 0.75`
- `raw_top_margin < 0.08`
- selected rank `> 1`

### Files created

- `bridge/depot_name_to_depot_id_candidates_v2.csv`
- `bridge/depot_identity_crosswalk_final_v2.csv`
- `reports/depot_identity_resolution_report_v2.md`
- `notebooks/03_depot_identity_crosswalk_v2.ipynb`

### Current state

`bridge/depot_identity_crosswalk_final_v2.csv` currently has:

- `9` rows
- `5` rows with `review_status = accepted`
- `4` rows with `review_status = manual_review`

## 11. Stage 3D: Depot to UKPN bridge

This stage maps each depot to the most plausible UKPN asset context.

### Code used

- `scripts/depot_to_ukpn_bridge_v2.py`

### Inputs used

- `bridge/depot_identity_crosswalk_final_v2.csv`
- `canonical/ukpn/ukpn_secondary_site`
- `canonical/ukpn/ukpn_secondary_transformer`
- `canonical/ukpn/ukpn_grid_primary_site`
- `canonical/ukpn/ukpn_ltds_transformer_2w`
- `canonical/ukpn/ukpn_ltds_true_peak_demand`

### Core demand proxy

Depot required capacity is estimated as:

```text
required_kva = max(connection_point_kva, total_chargepoint_kw / 0.95)
```

### Candidate classes

The script builds:

- secondary candidates from `ukpn_secondary_site` plus rolled-up transformer information
- primary candidates from `ukpn_grid_primary_site` plus LTDS transformer and firm-capacity information

### Weighted score

The component weights are:

```text
distance_score     0.30
region_score       0.20
voltage_score      0.15
capacity_score     0.20
demand_type_score  0.15
```

### Thresholds and hard filters

```text
SECONDARY_MAX_DISTANCE_KM = 8.0
PRIMARY_MAX_DISTANCE_KM   = 20.0
REVIEW_CONFIDENCE_THRESHOLD = 0.65
REVIEW_MARGIN_THRESHOLD     = 0.10
PRIMARY_MIN_DEPOT_KVA       = 1000.0
PRIMARY_STRONG_DEPOT_KVA    = 2000.0
```

Hard rejects include:

- absurd distance
- impossible capacity:
  - reject when `candidate_capacity_kva < 0.75 * required_kva`
- primary candidate for too-small depot
- secondary candidate too small for a strong hub
- region outlier if regional prior is dominant and the candidate area disagrees

Distance score is implemented as an exponential decay with different scale lengths:

- secondary scale: `2 km`
- primary scale: `6 km`

### Assignment algorithm

Again, the final one-to-one mapping is solved globally with the Hungarian algorithm.

### Files created

- `bridge/depot_to_ukpn_candidates_v2.csv`
- `bridge/depot_to_ukpn_final_v2.csv`
- `reports/phase3_bridge_validation_v2.md`
- `notebooks/04_depot_to_ukpn_bridge_v2.ipynb`

### Current state

`bridge/depot_to_ukpn_final_v2.csv` currently has:

- `9` rows
- all `9` rows marked `review_status = manual_review`

## 12. Stage 3E: UKPN to SimBench archetype selection and depot node placement

This is the stage that picks the SimBench surrogate network and exact injection node(s).

### Code used

- `scripts/phase3_simbench_realization_v3.py`

### Inputs used

- `canonical/simbench/sb_node`
- `canonical/simbench/sb_line`
- `canonical/simbench/sb_transformer`
- `canonical/simbench/sb_transformer_type`
- `canonical/simbench/sb_load`
- `bridge/depot_identity_crosswalk_final_v2.csv`
- `bridge/depot_to_ukpn_final_v2.csv`
- `bridge/depot_to_ukpn_candidates_v2.csv`

### SimBench network feature engineering

The script computes network descriptors such as:

- bus count
- line count
- total line length
- transformer count
- transformer total/min/median/max capacity
- total connected load
- proxy load class
- topology size proxy
- customer density proxy

### Weighted SimBench archetype score

```text
voltage_class_score         0.20
demand_scale_score          0.20
transformer_capacity_score  0.20
topology_richness_score     0.15
load_class_score            0.10
headroom_proxy_score        0.15
```

### Key sizing formulas

```text
topology_requirement =
  max(120, customer_count * 3.4 + depot_kva * 0.32 + peak_kw * 0.06)
```

```text
required_surrogate_kw =
  max(peak_kw * 0.95, depot_kva * 2.2)   for primary
  max(peak_kw * 0.8,  depot_kva * 1.45)  otherwise
```

```text
required_transformer_kva =
  max(transformer_proxy * 0.75, peak_kw * 1.6, depot_kva * 3.0)      for primary
  max(transformer_proxy * 0.65, peak_kw * 1.25, depot_kva * 2.2, 500) otherwise
```

### Headroom proxy

```text
required = depot_max_capacity_kva * 1.10
available = transformer_capacity_total_kva - connected_load_total_kva / 0.95
```

The surrogate network is penalized if available headroom is too small, if the topology is too small, or if it belongs to fragile LV families.

### Node placement

For each selected SimBench network, the script builds a pandapower net and tests candidate injection buses.

Reactive power is derived from active power with power factor `0.95`:

```text
q_mvar = (active_kw * tan(arccos(0.95))) / 1000
```

Bus support score:

```text
support_score =
  0.35 * structural_fit
  + 0.35 * clip(node_rated_capacity_kva / (depot_kva * 2), 0, 1.5)
  + 0.20 * clip(adjacent_trafo_capacity_kva / (depot_kva * 2.5), 0, 1.5)
  + 0.10 * clip(connected_load_kva / max(depot_kva, 50), 0, 1.5)
```

Single-node placement score:

```text
placement_score_single =
  0.52 * clipped_ratio
  + 0.25 * voltage_preference
  + 0.23 * support_score
```

Pair placement score:

```text
placement_score_pair =
  0.58 * clipped_ratio
  + 0.18 * mean_support
  + 0.12 * mean_voltage_preference
  + 0.12
```

Placement confidence:

```text
confidence =
  0.28 * bridge_confidence
  + 0.34 * similarity_score
  + 0.38 * placement_score
  + status_bonus
  - composition_penalty
```

Capacity plausibility status:

- `ok` if ratio `>= 1.25`
- `tight` if ratio `>= 1.0`
- `risky` if ratio `>= 0.85`
- `exceeds` otherwise

### Files created

- `bridge/ukpn_to_simbench_archetype_candidates_v3.csv`
- `bridge/ukpn_to_simbench_archetype_final_v3.csv`
- `bridge/depot_to_simbench_node_candidates_v3.csv`
- `bridge/depot_to_simbench_node_final_v3.csv`
- `reports/ukpn_to_simbench_bridge_report_v3.md`
- `reports/depot_to_simbench_node_report_v3.md`
- `reports/phase3_completion_status_v3.md`
- `notebooks/06_ukpn_to_simbench_bridge_v3.ipynb`
- `notebooks/07_phase3_simbench_visualization_v3.ipynb`

### Current state

`bridge/depot_to_simbench_node_final_v3.csv` currently has:

- `9` rows
- `9` rows with `review_status = accepted`
- `6` `single_node` placements
- `3` `composed_pair` placements
- `9` rows with `capacity_plausibility_status = ok`
- all `9` rows with confidence `0.99`

## 13. Stage 4: Time harmonization and scenario generation

This stage converts depot demand into 48 half-hour scenario injections.

### Code used

- `scenario_factory/time_harmonization_v2.py`
- `scenario_factory/injection_builder_v3.py`
- `scenario_factory/scenario_generator_v3.py`

### Inputs used

- `bridge/depot_to_simbench_node_final_v3.csv`
- `bridge/ukpn_to_simbench_archetype_candidates_v3.csv`
- `bridge/depot_to_simbench_node_candidates_v3.csv`
- `bridge/depot_identity_crosswalk_final_v2.csv`
- `bridge/integration/int_depot_background_load_1m`
- `canonical/optimise_prime/op_site_load_profile_summary`

### Canonical time grid

```text
DEFAULT_SCENARIO_DATE = 2022-08-31 00:00:00+00:00
CANONICAL_RESOLUTION_MINUTES = 30
horizon_steps = 48
```

### Background-load shape

Background telemetry from `bridge/integration/int_depot_background_load_1m` is grouped into half-hour slots using:

```text
slot = hour * 2 + floor(minute / 30)
```

Then averaged per depot and slot.

### EV-shape mode selection

Each row in `op_site_load_profile_summary` is assigned a mode by priority:

1. `flex_a`
2. `flex_b`
3. `flex_multi_event`
4. `profiled_connection`
5. `smart_charging`
6. `unmanaged_charging`

### Scenario families

`scenario_factory/injection_builder_v3.py` maps each family to:

```text
(mode, ev_scale, background_scale, apply_flex)
```

The current mapping is:

- `base_case_no_ev -> ("none", 0.0, 0.72, False)`
- `historical_replay_like_unmanaged -> ("unmanaged_charging", 1.0, 1.0, False)`
- `historical_replay_like_smart -> ("smart_charging", 0.70, 0.88, False)`
- `flex_off -> ("profiled_connection", 1.08, 1.02, False)`
- `flex_on -> ("flex_multi_event", 0.65, 0.90, True)`
- `peak_ev -> ("unmanaged_charging", 1.45, 1.08, False)`
- `stress_boundary -> ("unmanaged_charging", 2.60, 1.25, False)`
- `forced_overload -> ("unmanaged_charging", 18.00, 3.50, False)`
- `uncertainty_alt_bridge -> ("smart_charging", 1.18, 1.02, False)`
- `uncertainty_alt_load -> ("unmanaged_charging", 1.40, 1.18, False)`

### Reactive power formula

Again with power factor `0.95`:

```text
reactive_power_mvar(active_kw) = active_kw * tan(arccos(0.95)) / 1000
```

### Primary-secondary split

If a depot is placed on a composed pair of nodes, total load is split by normalized shares:

```text
primary_share = primary_share / (primary_share + secondary_share)
secondary_share = secondary_share / (primary_share + secondary_share)
```

### Scenario manifest rules

Baseline scenario families are generated for every depot:

- `base_case_no_ev`
- `historical_replay_like_unmanaged`
- `historical_replay_like_smart`
- `peak_ev`
- `flex_off`

Targeted scenarios are then added for:

- `flex_on -> Mount Pleasant`
- `stress_boundary -> Camden`
- `forced_overload -> Bexleyheath`
- `uncertainty_alt_bridge -> Whitechapel`
- `uncertainty_alt_load -> Premier Park`

### Files created

- `scenarios/scenario_manifest_v3.csv`
- `scenarios/scenario_manifest_v3.parquet`

## 14. Stage 5: Solver execution

This is the actual electrical simulation stage.

### Code used

- `solver/run_phase4_mvp_v3.py`

### Inputs used

- `scenarios/scenario_manifest_v3.csv`
- scenario injections built by `scenario_factory/injection_builder_v3.py`
- raw SimBench network tables from:
  - `raw/simbench/1-complete_data-mixed-all`

### Net construction

For each `simbench_network_id`, the solver:

1. filters the raw SimBench tables to that network
2. builds a pandapower net using `BuildNet`
3. creates a synthetic slack/ext-grid if the network has none
4. adds one or two scenario loads at the chosen injection bus(es)

### Power-flow algorithm

For each timestep:

1. try Newton-Raphson:
   - `pp.runpp(... algorithm="nr")`
2. if it fails, try backward-forward sweep:
   - `pp.runpp(... algorithm="bfsw")`

### Scenario tiering

```text
violation if v_min < 0.95 or max_loading >= 100
near      if v_min < 0.96 or max_loading >= 95
safe      otherwise
```

where:

```text
max_loading = max(max_line_loading, max_trafo_loading)
```

### Stress metric

For each timestep:

```text
stress =
  max(
    max(0, (0.97 - v_min) * 250),
    max(0, max_line_loading - 85),
    max(0, max_trafo_loading - 85)
  )
```

### Files created

- `solver/outputs/phase4_mvp_v3/scenario_results_summary_v3.csv`
- `solver/outputs/phase4_mvp_v3/scenario_results_summary_v3.parquet`
- `solver/outputs/phase4_mvp_v3/timeseries_results_v3.parquet`
- `reports/phase4_mvp_design_v3.md`
- `reports/phase4_mvp_run_report_v3.md`
- `notebooks/12_phase4_mvp_solver_v3.ipynb`

### Current state

`solver/outputs/phase4_mvp_v3/scenario_results_summary_v3.csv` currently has:

- `50` scenarios
- `33` `safe`
- `16` `near`
- `1` `violation`

Current family counts:

- `9` `base_case_no_ev`
- `9` `historical_replay_like_unmanaged`
- `9` `historical_replay_like_smart`
- `9` `peak_ev`
- `9` `flex_off`
- `1` `flex_on`
- `1` `stress_boundary`
- `1` `forced_overload`
- `1` `uncertainty_alt_bridge`
- `1` `uncertainty_alt_load`

## 15. Stage 6: Dashboard payload generation

This is the final representation layer.

### Code used

- `dashboard/build_dashboard_payload_v3_presentation.py`

### Inputs used

- `bridge/depot_identity_crosswalk_final_v2.csv`
- `bridge/depot_to_ukpn_final_v2.csv`
- `bridge/depot_to_simbench_node_final_v3.csv`
- `scenarios/scenario_manifest_v3.csv`
- `solver/outputs/phase4_mvp_v3/scenario_results_summary_v3.csv`
- `solver/outputs/phase4_mvp_v3/timeseries_results_v3.parquet`
- raw WS2 telemetry files:
  - `brand_a_poslog_gp*.csv`
  - `brand_a_charging*.csv`
  - `brand_a_consumption*.csv`

### Dashboard thresholds

```text
v_min_limit        = 0.95
v_max_limit        = 1.05
v_near_low         = 0.97
v_near_high        = 1.03
line_loading_limit = 100
thermal_near_limit = 90
```

### Important representation decision: routes are not real map routes

The raw telematics used by the dashboard does **not** expose latitude/longitude in the dashboard builder. The dashboard therefore does **not** draw true routes. It shows intensity/activity only.

This is stated directly in the code:

- raw telematics exposes movement, charging, and consumption signals
- raw telematics does not provide usable lat/lon for route plotting in this stage

### Vehicle-presence simulation

The dashboard estimates on-site vehicle state using telemetry activity ratios:

```text
moving_ratio   = max(avg_speed / 35, moving / max_moving)
charging_ratio = max(charging / max_charging, plugged / max_plugged)
estimated_charging   = round(charging_capacity * sqrt(charging_ratio))
estimated_in_transit = round(transit_cap * sqrt(moving_ratio))
```

The remaining vehicles are balanced between idle and offsite buckets so total vehicle count stays consistent with the assigned depot fleet.

### Geometry cloning

The dashboard does not use actual UKPN feeder geometry. It clones the SimBench surrogate bus coordinates around the chosen UKPN anchor.

```text
scale = min(0.12, 0.018 / max_span)
clone_lon = anchor_lon + (bus_lon - injection_lon) * scale
clone_lat = anchor_lat + (bus_lat - injection_lat) * scale
```

Node types represented:

- `simbench_bus`
- `depot`
- `ukpn_anchor`

Edge kinds represented:

- `line`
- `trafo`
- `bridge`

Bridge edges explicitly connect:

- depot -> UKPN anchor
- UKPN anchor -> primary injection node
- UKPN anchor -> secondary injection node, if a second node exists

### Files created

Under `dashboard/public/data/phase1/dashboard_bundle/`:

- `manifest.json`
- `nodes.json`
- `edges.json`
- `scenarios.json`
- `demo_scenarios.json`
- `kpis_dataset.json`
- `scenario_payloads/<scenario_id>.json`

Mirrored legacy copy:

- `dashboard/public/data/phase1/dashboard_bundle_v3_presentation/`

Reports:

- `reports/dashboard_payload_contract_v3_presentation.md`
- `reports/dashboard_vehicle_presence_simulation_audit_v1.md`
- `notebooks/09_dashboard_payload_generation_v3_presentation.ipynb`

### Current dashboard state

From `dashboard/public/data/phase1/dashboard_bundle/manifest.json`:

- dataset: `DigitalTwin_final phase4_mvp_v3_presentation`
- created at: `2026-04-15T08:16:01.103077+00:00`
- `50` scenarios
- `2,838` nodes
- `935` lines
- `15` transformers

From the current payload files:

- node types:
  - `2,820` `simbench_bus`
  - `9` `depot`
  - `9` `ukpn_anchor`
- edge kinds:
  - `935` `line`
  - `15` `trafo`
  - `21` `bridge`
- scenario tiers:
  - `33` `safe`
  - `16` `near`
  - `1` `violation`

## 16. Files you would edit to change behavior

If you want to change a specific part of the pipeline, these are the most important files:

- acquisition source paths and raw layout:
  - `src/config.py`
  - `src/acquisition/sources.py`
- manifest and validation rules:
  - `src/validation/schema_registry_builder.py`
  - `src/validation/ingestion_report_builder.py`
- Optimise Prime canonical rules:
  - `src/canonical/optimise_prime.py`
  - `src/canonical/common.py`
- SimBench canonical rules:
  - `src/canonical/simbench.py`
- UKPN canonical rules:
  - `src/canonical/ukpn.py`
- integration bridge and background-load allocation:
  - `src/bridge/phase3.py`
- depot/site identity rebuild:
  - `scripts/ws2_identity_rebuild_v2.py`
- depot-name to depot-id matching:
  - `scripts/depot_identity_crosswalk_v2.py`
- depot to UKPN matching:
  - `scripts/depot_to_ukpn_bridge_v2.py`
- UKPN to SimBench surrogate and node placement:
  - `scripts/phase3_simbench_realization_v3.py`
- scenario family definitions and scaling:
  - `scenario_factory/injection_builder_v3.py`
  - `scenario_factory/scenario_generator_v3.py`
  - `scenario_factory/time_harmonization_v2.py`
- solver thresholds and stress metric:
  - `solver/run_phase4_mvp_v3.py`
- dashboard representation, telemetry activity, and geometry cloning:
  - `dashboard/build_dashboard_payload_v3_presentation.py`

## 17. Bottom-line interpretation

The current dashboard is not a direct visualization of raw UKPN feeders or raw vehicle GPS traces. It is the end result of:

1. canonicalizing three source families into a shared relational structure
2. reconstructing depot identity from fragmented WS2 records
3. assigning each depot to a UKPN context using weighted similarity plus hard engineering filters
4. assigning each depot to a SimBench surrogate feeder and injection node using another weighted match plus power-flow-based placement testing
5. generating 48-step half-hour scenarios
6. solving those scenarios in pandapower
7. projecting the resulting surrogate geometry and telemetry activity into a dashboard bundle

So the dashboard is best understood as a **representative hybrid digital twin**, not as a raw-data replay.
