# Phase 4 Phase 3.9 Public-EV Next Steps

## Summary

Existing QA-passing candidates in `phase39_2_balanced_005_r3` did not contain active public EV load: `0 / 10` QA-passing candidates had active public EV demand points.

A targeted Phase 3.9 public-EV candidate snapshot was generated:
- Snapshot: `phase39_3_public_ev_moderate_010`
- Pilot mode: `public_ev_moderate`
- Selected secondary areas: `10`
- Total candidates: `50`
- QA-passing candidates: `40`
- QA-passing public-EV-bearing secondary areas: `8`

The second controlled Phase 4 pilot was then run:
- Snapshot: `phase4_phase39_public_ev_pilot_001`
- Verdict: `PUBLIC_EV_PHASE4_PILOT_PASS_WITH_CAVEATS`
- Scenario families: `base_no_ev`, `current_known_ev`, `public_ev_pressure_low`, `public_ev_pressure_medium`
- Topology candidates used: `5`
- Secondary areas used: `5`
- Clean labels: `960`
- Invalid/nonconverged labels: `0`
- Convergence rate: `100%`

## Candidates Used

- `phase3_9_topology:phase3_9_secondary_area:LPN-S000000011570:average_brownfield`
- `phase3_9_topology:phase3_9_secondary_area:LPN-S000000011742:average_brownfield`
- `phase3_9_topology:phase3_9_secondary_area:LPN-S000000034218:average_brownfield`
- `phase3_9_topology:phase3_9_secondary_area:LPN-S000000040167:average_brownfield`
- `phase3_9_topology:phase3_9_secondary_area:LPN-S000000050264:average_brownfield`

## Public EV Findings

- Active public EV rows: `576`
- Active public EV stations: `6`
- `base_no_ev` public EV kW: `0.000000`
- `public_ev_pressure_low` public EV kW: `993.384311`
- `public_ev_pressure_medium` public EV kW: `1876.392588`
- Low/medium public-EV ordering is now meaningful: low is positive and below medium.
- Public-EV profile diversity is validated for this pilot: unique normalized profile count is `3`, profiles are not all perfect scaled copies, and no station exceeds capacity.

## Critical Elements

The pilot produced `6` violating scenarios and `66` violating solver steps. Violations are retained as screening labels, not operational approval. Critical element attribution is present for all violating steps, with LV generated feeder lines as the dominant critical elements.

## Readiness

Dashboard export is not allowed yet. The local/global headroom scope bug, missing-as-zero rendering, and required preservation of `topology_candidate_id`, `candidate_type`, `secondary_area_id`, and `scenario_family` must be fixed first.

Label-bank expansion remains blocked for serious expansion. This pilot can inform a small, gated public-EV expansion design, but external validation and broader topology diversity are still required.

GNN remains blocked. Do not train the GNN from this pilot.

Do not proceed to full London from this state.
