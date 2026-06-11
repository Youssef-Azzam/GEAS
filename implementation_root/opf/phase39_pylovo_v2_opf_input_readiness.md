# Phase39 PyLoVo v2 OPF Input Readiness

- Snapshot: `phase39_pylovo_backed_pilot_020_corrected_assignment_v2`
- Valid OPF-mitigation candidates: 3
- Control variables: 12
- Total controllable base kW: 33.6
- OPF was run: `False`

## Caveats

- OPF control variables are built only for valid violation candidates with represented public-EV load.
- Optimise Prime flexibility evidence is present locally but is not directly joined to these public-EV point IDs.
- Energy/time-window fields are smoke-test placeholders and must be replaced before operational OPF.

## Control Variables

| Area | Demand point | Bus | Base kW | Min kW | Max kW | Type |
|---|---|---|---:|---:|---:|---|
| LPN-S000000008099 | `phase3_9_demand:public_ev:5083339` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000008099:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000002` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:121586` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000005` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:121982` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000008` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:122071` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000009` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:151980` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000013` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:33111` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000023` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:53505` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000029` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:56283` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000032` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030013 | `phase3_9_demand:public_ev:56315` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030013:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000033` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030257 | `phase3_9_demand:public_ev:152456` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030257:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000005` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030257 | `phase3_9_demand:public_ev:157532` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030257:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000009` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
| LPN-S000000030257 | `phase3_9_demand:public_ev:56233` | `phase3_9_topology:phase3_9_secondary_area:LPN-S000000030257:pylovo_backed_street_routed_corrected_assignment_v2:pylovo_node:1000024` | 2.80 | 0.00 | 2.80 | `public_ev_shiftable` |
