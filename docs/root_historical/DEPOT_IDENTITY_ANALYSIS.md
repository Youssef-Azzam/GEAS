# Depot Identity Signals - Canonical Build Analysis

**Date:** 2026-04-14
**Source:** Optimise Prime WS2 Canonicalization
**Status:** Complete

---

## Executive Summary

The canonical build consolidates depot identity signals from **9 active depots** across 4 primary data domains:
- **Sites:** 10 locations (9 linked to depots, 1 orphaned)
- **Infrastructure:** 130 chargepoints (all assigned, 904.8 kW capacity)
- **Fleet:** 703 vehicles (527 assigned, 176 unassigned)
- **Operations:** 36,881+ dispatch records, 87 throttle policies

**Critical Data Quality Issue:** 176 vehicles (25% of fleet) have NULL depot_id assignments requiring investigation.

---

## 1. OP_BUILDING_SITE TABLE

**Purpose:** Physical location registry linking electrical infrastructure to operational depots

| Metric | Value |
|--------|-------|
| Total sites | 10 |
| Sites linked to depots | 9 |
| Unlinked sites | 1 |
| NULL linked_depot_ids | 1 |

### Site → Depot Mapping

| Site ID | Site Name | Linked Depot | Status |
|---------|-----------|--------------|--------|
| 55876 | Main LV Switchboard (E.L & Power Room) | Depot 1 | Primary meter |
| 55879 | Main Warehouse LV Switchboard | Depot 3 | Primary meter |
| 55882 | Unit 23 G28 Plant Room Main LV Switchboard | Depot 6 | Primary meter |
| 55887 | TX 1 Main LV Switchboard (Basement HV1 Room) | Depot 4 | Primary meter (2800 kVA) |
| 55890 | Main LV Switchboard (Basement Switch Room) | Depot 7 | Primary meter |
| 55893 | Incomer Supply No1 Main LV Switchboard | Depot 2 | Primary meter |
| 55898 | Main LV Switchboard (Basement Switch Room) | Depot 5 | Primary meter |
| 63745 | Mains | Depot 8 | Secondary meter |
| 63746 | A15 Mains | Depot 9 | Secondary meter |
| 68763 | EV Charge Point | **UNLINKED** | **⚠ Data Quality Issue** |

**Finding:** Site 68763 ("EV Charge Point") is orphaned. Indicates either standalone charging location or data migration gap.

---

## 2. OP_DEPOT TABLE

**Purpose:** Operational depot registry with connection configurations

| Metric | Value |
|--------|-------|
| Total depot records | 10 |
| Active (Physical) | 9 |
| Deleted | 1 |

### Depot Configuration

| Depot | Status | kVA | Meter Site | Buffer kW | Priority Opt |
|-------|--------|-----|------------|-----------|--------------|
| 1 | ACTIVE | 40 | 55876 | 6 | No |
| 2 | ACTIVE | 250 | 55893 | 37 | No |
| 3 | ACTIVE | 140 | 55879 | 8 | No |
| 4 | ACTIVE | **2800** | 55887 | 21 | No |
| 5 | ACTIVE | 69 | 55898 | 13 | No |
| 6 | ACTIVE | 250 | 55882 | 25 | **Yes** |
| 7 | ACTIVE | 245 | 55890 | 26 | No |
| 8 | ACTIVE | 125 | 63745 | 11 | No |
| 9 | ACTIVE | 245 | 63746 | 10 | No |
| 10 | DELETED | — | — | — | — |

**Key Findings:**
- Depot 4 dominates: 2800 kVA = 59% of total system capacity
- Depot 6 is ONLY depot with prioritization optimization enabled
- Consistent buffer allocations across all depots (6-37 kW)
- All on fleet_id = 1 (single logical fleet)

---

## 3. OP_CHARGEPOINT TABLE

**Purpose:** Physical charging point inventory

| Metric | Value |
|--------|-------|
| Total chargepoints | 130 |
| All chargepoints assigned | 100% |
| Total capacity | 904.8 kW |
| Avg per chargepoint | 6.96 kW |

### Chargepoint Deployment by Depot

| Depot | Count | Rating (kW) | % of Fleet | Notes |
|-------|-------|-------------|-----------|-------|
| 1 | 3 | 21.9 | 2.4% | Small hub |
| 2 | 12 | 43.2 | 4.8% | Medium |
| 3 | 14 | 102.2 | 11.3% | Medium |
| 4 | **47** | **343.1** | **37.9%** | **Dominant hub** |
| 5 | 3 | 21.9 | 2.4% | Minimal |
| 6 | **27** | **197.1** | **21.8%** | **Secondary hub** |
| 7 | 18 | 131.4 | 14.5% | Significant |
| 8 | 3 | 21.9 | 2.4% | Remote |
| 9 | 3 | 21.9 | 2.4% | Remote |

**Findings:**
- All chargepoints properly assigned (no orphaned units)
- Depot 4 + Depot 6 = 60% of total infrastructure
- Small depots (1, 5, 8, 9) standardized at 3 chargepoints each (21.9 kW)

---

## 4. OP_VEHICLE TABLE

**Purpose:** Fleet allocation registry

| Metric | Value |
|--------|-------|
| Total vehicles | 703 |
| Assigned to depots | 527 (75%) |
| **Unassigned (NULL)** | **176 (25%)** |

### Vehicle Allocation by Depot

| Depot | Active Vehicles | % of Assigned | Status |
|-------|-----------------|---------------|--------|
| 1 | 57 | 10.8% | |
| 2 | 48 | 9.1% | |
| 3 | 53 | 10.1% | |
| 4 | **126** | **23.9%** | **Largest fleet** |
| 5 | 19 | 3.6% | Smallest |
| 6 | 54 | 10.2% | |
| 7 | **72** | **13.7%** | **Second largest** |
| 8 | 27 | 5.1% | |v
| 9 | 71 | 13.5% | |
| **UNASSIGNED** | **176** | **25.0%** | **⚠ CRITICAL** |

**Critical Finding:** 176 vehicles (25% of total fleet) have unassigned depot_ids. Root causes could be:
1. Vehicles in transit between depots
2. Fleet transfers not yet completed in source data
3. Historical records from previous iterations
4. Spare pool / undeployed vehicles

**Recommendation:** Validate and assign depot_id for all unassigned vehicles before Phase 3.

---

## 5. WS2 OPERATIONAL/SUMMARY TABLES

Canonical tables mapping to WS2 tables 28, 29, 32+:

| Canonical Table | Raw Source File | Rows | Depot Coverage | Purpose |
|-----------------|-----------------|------|-----------------|---------|
| op_flex_dispatch | flexibility_dispatches_*.csv | 36,881 | 10/10 (100%) | Planned flexibility dispatch operations |
| op_flex_interval | planned_flexibility_events_*.csv | 16,969 | N/A | Temporal flexibility intervals |
| op_tou_throttle_interval | time_of_use_throttling_*.csv | 87 | 8/9 (89%) | Time-of-use throttle controls |
| op_profiled_connection_plan | profiled_connections_*.csv | 9 | 9/9 (100%) | Connection profiles |
| op_building_load_measurement | building_load_measures_*.csv | 511,587 | N/A | Demand telemetry (time-series) |

**Observations:**
- `op_flex_dispatch` includes Depot 10 records (historical data preserved)
- `op_tou_throttle_interval` covers 8/9 depots → Depot 5 has no throttle rules
- `op_building_load_measurement` contains 511K+ demand signal records
- All operational tables maintain depot_id keys for joining

---

## 6. CONSOLIDATED DEPOT IDENTITY PROFILES

### Depot 1: Small Operations Hub
- **Connection:** 40 kVA (smallest)
- **Sites:** 55876 (Main LV Switchboard - Power Room)
- **Infrastructure:** 3 chargepoints (21.9 kW)
- **Fleet:** 57 vehicles (10.8% of assigned)
- **Configuration:** Basic, no priority optimization

### Depot 2: Medium Hub
- **Connection:** 250 kVA
- **Sites:** 55893 (Incomer Supply No1)
- **Infrastructure:** 12 chargepoints (43.2 kW)
- **Fleet:** 48 vehicles (9.1% of assigned)

### Depot 3: Medium Hub
- **Connection:** 140 kVA
- **Sites:** 55879 (Main Warehouse)
- **Infrastructure:** 14 chargepoints (102.2 kW)
- **Fleet:** 53 vehicles (10.1% of assigned)

### Depot 4: PRIMARY/FLAGSHIP HUB ⭐⭐⭐
- **Connection:** 2800 kVA (59% of total system capacity)
- **Sites:** 55887 (TX 1 Main LV Switchboard - largest facility)
- **Infrastructure:** 47 chargepoints (343.1 kW = 38% of fleet)
- **Fleet:** 126 vehicles (23.9% of assigned)
- **Role:** Dominant operations center and fleet concentration point

### Depot 5: Minimal Hub
- **Connection:** 69 kVA (second smallest)
- **Sites:** 55898 (LV Switchboard)
- **Infrastructure:** 3 chargepoints (21.9 kW)
- **Fleet:** 19 vehicles (3.6% of assigned = smallest)
- **Note:** No TOU throttle rules defined

### Depot 6: SECONDARY HUB (Optimized) ⭐⭐
- **Connection:** 250 kVA
- **Sites:** 55882 (Unit 23 G28 Plant Room)
- **Infrastructure:** 27 chargepoints (197.1 kW = 22% of fleet)
- **Fleet:** 54 vehicles (10.2% of assigned)
- **Distinction:** ONLY depot with priority optimization enabled

### Depot 7: Medium-Large Hub
- **Connection:** 245 kVA
- **Sites:** 55890 (LV Switchboard - Basement)
- **Infrastructure:** 18 chargepoints (131.4 kW)
- **Fleet:** 72 vehicles (13.7% of assigned = second largest)

### Depot 8: Secondary/Remote Site
- **Connection:** 125 kVA
- **Sites:** 63745 (Mains - secondary meter)
- **Infrastructure:** 3 chargepoints (21.9 kW)
- **Fleet:** 27 vehicles (5.1% of assigned)

### Depot 9: Secondary/Remote Hub
- **Connection:** 245 kVA
- **Sites:** 63746 (A15 Mains - secondary meter)
- **Infrastructure:** 3 chargepoints (21.9 kW)
- **Fleet:** 71 vehicles (13.5% of assigned)

---

## 7. Data Quality Summary

| Issue | Severity | Count | Resolution |
|-------|----------|-------|-----------|
| ⚠ Unlinked site | MEDIUM | 1 | Link site 68763 to depot or mark standalone |
| ⚠ Unassigned vehicles | **HIGH** | 176 (25%) | Assign depot_id or reclassify status |
| ⚠ Depot 5 no throttle rules | LOW | 1 | Define TOU controls if applicable |
| ✓ All chargepoints assigned | — | 130 | No action |
| ✓ Depot linkage complete | — | 9/10 | No action (1 deleted) |

---

## 8. Depot Classification Hierarchy

```
System Tier 1: Primary Operations Hub
├─ Depot 4: Flagship (2800 kVA, 126 vehicles, 47 CPs)

System Tier 2: Secondary Hubs
├─ Depot 6: Optimized (250 kVA, 54 vehicles, 27 CPs) [Priority Optimization ON]
├─ Depot 7: Major (245 kVA, 72 vehicles, 18 CPs)

System Tier 3: Medium Hubs
├─ Depot 2: Medium (250 kVA, 48 vehicles, 12 CPs)
├─ Depot 3: Medium (140 kVA, 53 vehicles, 14 CPs)

System Tier 4: Small Hubs
├─ Depot 1: Small (40 kVA, 57 vehicles, 3 CPs)
├─ Depot 5: Minimal (69 kVA, 19 vehicles, 3 CPs)

System Tier 5: Remote/Secondary Sites
├─ Depot 8: Remote (125 kVA, 27 vehicles, 3 CPs)
├─ Depot 9: Remote (245 kVA, 71 vehicles, 3 CPs)

System Tier 6: Inactive
└─ Depot 10: DELETED

Unassigned Fleet Pool
└─ 176 vehicles (NULL depot_id) [Requires assignment]
```

---

## 9. Canonical Schema Summary

**17 tables across 5 logical domains:**

| Domain | Tables | Record Count |
|--------|--------|--------------|
| Infrastructure | op_building_site (10), op_chargepoint (130), op_chargepoint_type (8), op_chargepoint_socket (130) | 278 |
| Fleet | op_vehicle (703), op_ev_type (2) | 705 |
| Operations | op_depot (10), op_building_device (?), op_building_load_measurement (511,587), op_cp_measurement (?) | 511,597+ |
| Planning | op_flex_plan (1,082), op_flex_dispatch (36,881), op_flex_interval (16,969), op_tou_tariff_plan (20), op_tou_throttle_interval (87), op_profiled_connection_plan (9), op_profiled_connection_interval (9) | 55,057 |
| **TOTAL** | **17 tables** | **567,637+** |

---

## 10. Key Files & Paths

```
/a/coding/Projects/USSEE/Implementations/DigitalTwin_final/

canonical/optimise_prime/
├── op_depot/part-00000.parquet                    (10 rows)
├── op_building_site/part-00000.parquet            (10 rows)
├── op_chargepoint/part-00000.parquet              (130 rows)
├── op_chargepoint_type/part-00000.parquet         (8 rows)
├── op_chargepoint_socket/part-00000.parquet       (130 rows)
├── op_vehicle/part-*.parquet                      (703 rows)
├── op_ev_type/part-00000.parquet                  (2 rows)
├── op_flex_dispatch/part-00000.parquet            (36,881 rows)
├── op_flex_interval/part-00000.parquet            (16,969 rows)
├── op_flex_plan/part-00000.parquet                (1,082 rows)
├── op_tou_throttle_interval/part-00000.parquet    (87 rows)
├── op_tou_tariff_plan/part-00000.parquet          (20 rows)
├── op_profiled_connection_plan/part-00000.parquet (9 rows)
├── op_profiled_connection_interval/part-00000.parquet (9 rows)
├── op_building_load_measurement/part-*.parquet    (511,587 rows)
├── op_building_device/part-00000.parquet
└── op_cp_measurement/part-00000.parquet
```

---

## 11. Recommendations for Phase 3

1. **Resolve Data Quality Issues**
   - Assign depot_id for 176 unassigned vehicles
   - Link site 68763 to appropriate depot
   - Define TOU throttle rules for Depot 5

2. **Validate Depot Identity Consistency**
   - Cross-check depot_id references across all 17 tables
   - Verify chargepoint type ratings are canonical
   - Validate vehicle registration dates vs. depot assignment dates

3. **Prepare Bridge Layer**
   - Map depot identity signals to external systems (SimBench grids, UKPN regions)
   - Document any necessary depot re-scaling for grid integration
   - Establish depot-to-asset traceability matrix

4. **Operational Readiness**
   - Document capacity constraints per depot (connection, chargepoint, fleet)
   - Establish monitoring thresholds for each depot tier
   - Validate priority optimization logic for Depot 6

---

**Generated:** 2026-04-14
**Next Phase:** Phase 3 - Bridge Layer Mapping (SimBench + UKPN integration)
