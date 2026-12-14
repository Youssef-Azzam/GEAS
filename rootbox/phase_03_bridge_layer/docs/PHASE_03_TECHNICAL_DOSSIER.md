# Phase 03 Technical Dossier

## Mission

Phase 03 builds the bridge layer for the representative hybrid twin:

- Optimise Prime gives the depot, charger, and building-load reality
- UKPN gives the real network context and public utility constraints
- SimBench gives the executable electrical graph

This phase does **not** claim exact UKPN feeder truth. It creates a scored, reviewable, representative bridge.

Current measured state after the latest run:

| Metric | Value |
|---|---:|
| Validation status | `pass_with_review` |
| Depots in scope | `10` |
| Depots matched | `9` |
| Unmatched depots | `1` |
| Manual review rows | `10` |
| Secondary-to-SimBench rows | `8` |
| Depot-to-node rows | `9` |
| Socket-to-node rows | `0` |
| Non-EV load allocation rows | `1,112` |
| Background load rows | `54,932,689` |
| Quarantined telemetry serials | `6` |

## Pipeline Map

```mermaid
flowchart LR
    A["canonical/optimise_prime/*"] --> D["Depot feature builder"]
    B["canonical/ukpn/*"] --> E["UKPN candidate builder"]
    C["canonical/simbench/*"] --> F["SimBench surrogate builder"]
    D --> G["Depot x UKPN scorer"]
    E --> G
    G --> H["int_depot_candidate_assignment"]
    H --> I["UKPN secondary -> SimBench substation matcher"]
    F --> I
    I --> J["int_ukpn_secondary_to_sb_substation"]
    H --> K["Depot -> SimBench node placement"]
    F --> K
    K --> L["int_op_depot_to_sb_node"]
    L --> M["Optional socket inheritance"]
    M --> N["int_op_socket_to_sb_node"]
    J --> O["Non-EV load allocation"]
    F --> O
    O --> P["int_non_ev_load_allocation"]
    A --> Q["Background load bridge"]
    Q --> R["int_depot_background_load_1m"]
    H --> S["Manual review queue"]
    G --> T["Candidate rankings"]
    T --> U["reports/phase3_*"]
```

## Standards And References

- UKPN LV supply characteristics:
  https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.2-supply-characteristics-LVmetered-unmetered-customers/
- UKPN HV and EHV supply characteristics:
  https://library.ukpowernetworks.co.uk/library/en/Connectionsquotations/worksinformation/4.3-supply-characteristics-for-HV-and-EHV-Points-of-supply/
- UKPN commercial EV connection guidance:
  https://www.ukpowernetworks.co.uk/low-carbon-technology-commercial/electric-vehicles-cost-time-and-whats-involved
- UKPN Open Data Portal:
  https://www.ukpowernetworks.co.uk/our-company/open-data-portal
- SimBench:
  https://simbench.de/en/

How these are used here:

1. UKPN voltage classes anchor the secondary-vs-primary logic.
2. The UKPN LV 400A boundary supports the derived `~300 kVA` LV plausibility line.
3. SimBench remains the electrical surrogate graph, not a claim about exact UKPN topology.

## What Phase 03 Produces

- `bridge/integration/int_depot_candidate_assignment`
- `bridge/integration/int_ukpn_secondary_to_sb_substation`
- `bridge/integration/int_op_depot_to_sb_node`
- `bridge/integration/int_op_socket_to_sb_node`
- `bridge/integration/int_non_ev_load_allocation`
- `bridge/integration/int_depot_background_load_1m`
- `reports/phase3_bridge_validation_v1.0.*`
- `reports/phase3_manual_review_queue_v1.0.csv`
- `reports/phase3_candidate_rankings_v1.0.csv`
- `reports/phase3_known_exceptions_v1.0.json`
- `schema/bridge_schema.sql`
- `erds/bridge_erd_v1.0.dbml`
- `data_dictionary/bridge_entities.md`
- `specs/phase3_bridge_assumptions_v1.0.json`

## Core Design Decision

```mermaid
flowchart TD
    A["Do we have exact depot geography + exact UKPN feeder topology?"] -->|No| B["Build representative hybrid bridge"]
    A -->|Yes| C["Build exact feeder twin"]
    B --> D["Expose confidence"]
    B --> E["Use manual review queue"]
    B --> F["Keep SimBench as executable surrogate"]
```

Phase 03 is explicitly on the **left-hand branch**.

## Algorithms And Heuristics

### 1. Depot feature build

Inputs:

- `op_depot`
- `op_chargepoint`
- `op_chargepoint_type`
- `op_chargepoint_socket`
- `op_building_site`
- `op_building_load_measurement`

Derived features per depot:

- `chargepoint_count`
- `total_chargepoint_rating_kw`
- `total_socket_count`
- `building_site_count`
- `peak_building_kw`
- `mean_building_kw`
- `avg_power_factor`
- `estimated_required_kva`
- `evidence_strength_score`

Main required-capacity formula:

```text
estimated_required_kva =
max(
  connection_point_kva,
  (peak_building_kw + total_chargepoint_rating_kw) / 0.95
)
```

Important note:

- `0.95` is an engineering approximation for active-to-apparent conversion here.
- It is a project assumption, not a UKPN standard.

### 2. UKPN secondary candidate build

Secondary candidates are aggregated from:

- `ukpn_secondary_site`
- `ukpn_secondary_transformer`

Main features:

- `candidate_capacity_kva`
- `service_voltage_kv`
- `secondary_voltage_v`
- `transformer_count`
- `candidate_data_richness`
- `candidate_has_geo`

Capacity rule:

```text
candidate_capacity_kva =
first positive of:
1. summed transformer ONAN kVA
2. site ONAN kVA * transformer count
3. max transformer ONAN kVA
```

### 3. UKPN primary candidate build

Primary candidates are aggregated from:

- `ukpn_grid_primary_site`
- `ukpn_ltds_transformer_2w`
- `ukpn_ltds_true_peak_demand`

Main features:

- `candidate_capacity_kva`
- `service_voltage_kv`
- `firm_capacity_kva`
- `peak_demand_kva`
- `candidate_data_richness`

Capacity rule:

```text
candidate_capacity_kva =
first positive of:
1. LTDS summed summer transformer MVA * 1000
2. site summer MVA * transformer count * 1000
3. LTDS firm capacity MW * 1000
```

### 4. Depot-to-UKPN scoring

Scoring dimensions:

- `region_score`
- `voltage_score`
- `capacity_score`
- `demand_size_score`
- `candidate_data_score`
- `evidence_score`

Confidence formula:

```text
confidence =
  0.10 * region_score +
  0.20 * voltage_score +
  0.30 * capacity_score +
  0.15 * demand_size_score +
  0.10 * candidate_data_score +
  0.15 * evidence_score
  - penalties
```

Penalties include:

- missing connection point
- missing building-site linkage
- candidate missing geography/postcode
- global non-geographic bridge penalty
- oversized secondary use for large depots
- primary use for very small depots

### 5. Voltage priors

These are **not** claimed as UKPN standards unless stated.

| Rule | Type | Why |
|---|---|---|
| `<= 300 kVA` strongly favors secondary | Derived rule | Consistent with UKPN LV 400A style boundary and 433V LV interpretation |
| `<= 1000 kVA` still strongly secondary-friendly | Data-driven rule | UKPN secondary transformer data has p95 around `1000 kVA` |
| `> 1500 kVA` penalizes secondary heavily | Soft heuristic | Large depots begin looking less plausible on ordinary secondary assets |
| `> 5000 kVA` becomes primary-only territory | Strong heuristic | Far beyond the common public secondary range in the current lake |

### 6. SimBench surrogate matching

SimBench substation matching uses:

- service-voltage closeness
- capacity closeness
- topology richness

Substation match score:

```text
0.45 * voltage_match_score +
0.35 * capacity_match_score +
0.20 * topology_score
```

### 7. Depot-to-node placement

Small and medium depots:

- prefer existing load nodes in the chosen SimBench service token
- fallback to busbar if no useful load proxy exists

Large depots / primary-context depots:

- prefer busbar or high-capacity node proxies

### 8. Socket inheritance

Socket mappings are only created if all are true:

- depot node confidence `>= 0.68`
- depot is **not** in manual review
- depot chargepoint count `<= 12`

Current measured result:

- `0` socket bridge rows

That is intentional, not a failure. The evidence threshold was not met strongly enough.

### 9. Non-EV load allocation

Allocation basis:

```text
allocation_weight =
sb_load_nominal_share_within_service_token
```

This is a representative load-share bridge, not an exact feeder disaggregation.

## Manual Review Logic

A depot enters the review queue if any of these are true:

- missing required capacity proxy
- confidence below `0.58`
- top-two candidates are too close with margin below `0.05`
- connection capacity evidence is missing and building evidence is too weak
- a primary-context match still needs engineering sign-off

Current measured outcome:

- all `9` matched depots still require review because the non-geographic bridge produces tied or near-tied candidate sets
- depot `10` remains unmatched

This is honest behavior for the current evidence level.

## Known Exceptions

The following charge-point telemetry serials are quarantined and excluded from bridge evidence:

- `Hitachi2`
- `hitachi2`
- `gp10977`
- `gp109856`
- `gp10988`
- `gpsec10027`

Why:

- they appear in `op_cp_measurement`
- they do not resolve to `op_chargepoint.evse_serialnumber`
- this is a known Phase 2 exception carried safely into Phase 3

## Function Glossary

| File | Function | Purpose |
|---|---|---|
| `src/bridge/phase3.py` | `run_phase3_bridge_layer()` | Runs the full bridge workflow |
| `src/bridge/phase3.py` | `_build_depot_feature_frame()` | Creates depot-side evidence features |
| `src/bridge/phase3.py` | `_aggregate_building_load_features()` | Streams building telemetry into depot/site summaries |
| `src/bridge/phase3.py` | `_build_secondary_candidate_frame()` | Aggregates UKPN secondary candidates |
| `src/bridge/phase3.py` | `_build_primary_candidate_frame()` | Aggregates UKPN primary candidates |
| `src/bridge/phase3.py` | `_score_candidate_pool()` | Scores depots against UKPN candidate pools |
| `src/bridge/phase3.py` | `_build_depot_candidate_assignments()` | Selects the best UKPN candidate per depot and builds the review queue |
| `src/bridge/phase3.py` | `_build_simbench_surrogate_features()` | Builds SimBench substation, node, and load surrogate features |
| `src/bridge/phase3.py` | `_rank_simbench_substations()` | Scores SimBench substations against UKPN context |
| `src/bridge/phase3.py` | `_build_secondary_to_substation_bridge()` | Writes UKPN secondary to SimBench substation mappings |
| `src/bridge/phase3.py` | `_rank_nodes_for_depot()` | Scores node-level placement candidates |
| `src/bridge/phase3.py` | `_build_depot_to_node_bridge()` | Writes final depot-level node assignments |
| `src/bridge/phase3.py` | `_build_socket_level_bridge()` | Writes optional socket inheritance rows |
| `src/bridge/phase3.py` | `_build_non_ev_load_allocation()` | Creates the service-token load-share bridge |
| `src/bridge/phase3.py` | `_write_background_load_series()` | Streams background-load minute series into the bridge lake |
| `src/bridge/phase3.py` | `_write_phase3_validation_reports()` | Writes validation JSON/Markdown and review CSVs |
| `src/orchestration/phase3.py` | `run_phase3()` | Orchestration wrapper for scripts and rootbox |
| `src/orchestration/phase3.py` | `load_phase3_summary()` | Notebook-friendly artifact loader |

## Output Paths To Check First

- `bridge/integration/`
- `reports/phase3_bridge_validation_v1.0.md`
- `reports/phase3_manual_review_queue_v1.0.csv`
- `reports/phase3_candidate_rankings_v1.0.csv`
- `specs/phase3_bridge_assumptions_v1.0.json`

## Bottom Line

Phase 03 now gives you:

- a real bridge layer
- explicit confidence
- explicit manual review
- explicit carry-forward handling of known telemetry exceptions
- explicit non-EV background-load bridging

What it still does **not** give you:

- exact depot geography
- exact public UKPN feeder truth
- solver-ready final injection package

That next part should be the following phase.
