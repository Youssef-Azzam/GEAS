# Phase 3.9 Failure Diagnosis Report

**Snapshot:** `20260429T210546Z`
**Generated:** 2026-04-30

## Summary

| Metric | Count |
|---|---|
| Total candidates | 25 |
| Converged | 17 |
| Non-converged | 8 |
| QA pass | **0** |
| QA fail | **25** |

## Root Cause Analysis

**Primary cause:** Excessive LV voltage drop driven by overestimated demand (no ADMD diversification) combined with residual load lumped at the LV transformer bus instead of distributed spatially. This produces unrealistically high feeder loading and catastrophic voltage collapse on end-of-feeder buses (v_min observed: 0.46–0.81 pu, threshold: 0.90 pu).

**Secondary causes:**
1. Linear load model: flat 1.5 kW/customer with no ADMD attenuation for large clusters
2. Residual load placed at secondary_site LV bus coordinates — all residual on one node
3. No voltage-drop pre-screen before accepting feeder length
4. Cable ampacity static without soil/depth/grouping derating
5. Transformer catalogue missing tap/vector metadata
6. EV loads deterministic at full connector power × 0.35 (no coincidence factor)
7. No central dense London / meshed LV caveat

## Failure Classification by Candidate

| Candidate | Class | v_min_pu | trafo_% | line_% |
|---|---|---|---|---|
| LPN-S000000031961:average_brownfield | nonconvergence | — | — | — |
| LPN-S000000031961:efficient_short_route | low_voltage | 0.543 | 89.4 | 91.6 |
| LPN-S000000031961:weak_grid_conservative | low_voltage | 0.627 | 84.8 | 65.2 |
| LPN-S000000031961:high_spare_capacity | low_voltage | 0.736 | 80.3 | 37.8 |
| LPN-S000000031961:route_uncertainty_longer_paths | nonconvergence | — | — | — |
| LPN-S000000040046:average_brownfield | low_voltage+trafo_overload | 0.463 | **103.6** | 71.2 |
| LPN-S000000040046:efficient_short_route | nonconvergence | — | — | — |
| LPN-S000000040046:weak_grid_conservative | low_voltage | 0.619 | 97.4 | 55.2 |
| LPN-S000000040046:high_spare_capacity | low_voltage | 0.688 | 93.0 | 43.6 |
| LPN-S000000040046:route_uncertainty_longer_paths | nonconvergence | — | — | — |
| LPN-S000000044004:average_brownfield | low_voltage+trafo_overload | 0.458 | **107.5** | 66.6 |
| LPN-S000000044004:efficient_short_route | nonconvergence | — | — | — |
| LPN-S000000044004:weak_grid_conservative | low_voltage+trafo_overload | 0.669 | **100.7** | 49.3 |
| LPN-S000000044004:high_spare_capacity | low_voltage | 0.756 | 96.8 | 36.8 |
| LPN-S000000044004:route_uncertainty_longer_paths | low_voltage+trafo_overload | 0.576 | **105.7** | 63.4 |
| LPN-S000000044010:average_brownfield | low_voltage | 0.505 | 51.2 | 45.7 |
| LPN-S000000044010:efficient_short_route | low_voltage | 0.667 | 50.0 | 60.1 |
| LPN-S000000044010:weak_grid_conservative | low_voltage | 0.729 | 49.7 | 46.0 |
| LPN-S000000044010:high_spare_capacity | low_voltage | **0.809** | 48.7 | 45.2 |
| LPN-S000000044010:route_uncertainty_longer_paths | low_voltage | 0.695 | 50.9 | 46.4 |
| LPN-S000000044114:average_brownfield | nonconvergence | — | — | — |
| LPN-S000000044114:efficient_short_route | nonconvergence | — | — | — |
| LPN-S000000044114:weak_grid_conservative | nonconvergence | — | — | — |
| LPN-S000000044114:high_spare_capacity | low_voltage+trafo_overload | 0.748 | **104.4** | 34.2 |
| LPN-S000000044114:route_uncertainty_longer_paths | low_voltage+trafo_overload | 0.512 | **117.3** | 62.1 |

> **Note:** LPN-S000000044010:high_spare_capacity (v_min=0.809) is closest to passing and is the target for first qa_pass=True after ADMD repair.

## Defect Register

| ID | Title | Severity | Fix Module |
|---|---|---|---|
| D1 | No ADMD diversification | **Critical** | `load_models.py`, `demand_point_builder.py` |
| D2 | Residual load at transformer bus | **Critical** | `demand_point_builder.py`, `lv_feeder_generator.py` |
| D3 | Transformer missing tap/vector metadata | High | `transformer_catalogue.yaml`, `pandapower_builder.py` |
| D4 | Cable ampacity static, no derating | High | `equipment_catalogue.py`, `uk_lv_cable_catalogue.yaml` |
| D5 | No voltage-drop pre-screen | **Critical** | `equipment_catalogue.py`, `lv_feeder_generator.py` |
| D6 | Road routing no civil impedance penalty | Medium | `road_graph_builder.py` |
| D7 | No building/UPRN load classification | Medium | `load_classification.py` |
| D8 | No central dense London caveat | Medium | `secondary_area_builder.py`, `topology_candidate_generator.py` |
| D9 | Phase imbalance not modelled | Low | `topology_qa.py` (flag only) |
| D10 | EV profiles deterministic | Medium | `load_models.py`, `demand_point_builder.py` |
| D11 | QA fields insufficient | High | `topology_qa.py` |
| D12 | GNN not blocked | **Critical** | Policy/governance |

## GNN Verdict

**BLOCKED.** No `qa_pass=True` candidates exist. GNN training on Phase 3.9 outputs must not proceed until Phase 4 label-readiness gates pass.
