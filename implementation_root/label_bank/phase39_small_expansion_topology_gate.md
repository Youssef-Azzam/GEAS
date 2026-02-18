# Phase 3.9 Small Expansion Topology Gate

- Verdict: `TOPOLOGY_GATE_PASS`
- Phase 3.9 snapshot: `phase39_small_label_bank_020`
- Generated candidates: 100
- QA-pass candidates: 63
- QA-pass secondary areas: 13
- Public-EV-bearing QA-pass candidates: 48
- Public-EV-bearing QA-pass areas: 10
- Central-dense QA-pass candidates: 5
- High public-EV pressure allowed: False
- Allowed Phase 4 families: `base_no_ev,current_known_ev,public_ev_pressure_low,public_ev_pressure_medium`

## Caveats

- This is a small gated expansion, not a full label bank.
- Phase 4 may consume qa_pass=True candidates only.
- Phase 3.9 topology remains representative RNM-lite, not hidden UKPN LV cable truth.
- Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain caveated.
- public_ev_pressure_high excluded: no QA-passing selected candidate has public_ev_count >= 6.

## Area Summary

| Secondary area | EV count | EV demand points | Depot demand points | QA-pass candidates | Central dense | Rating source | Failure reasons |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `phase3_9_secondary_area:LPN-S000000010265` | 2 | 2 | 0 | 0 | False | ukpn_secondary_postcode_area | powerflow_not_converged, v_min_below_configured_minimum |
| `phase3_9_secondary_area:LPN-S000000011044` | 0 | 0 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000011570` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000011666` | 1 | 1 | 0 | 0 | False | ukpn_secondary_postcode_area | line_loading_above_base_threshold |
| `phase3_9_secondary_area:LPN-S000000011742` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000022271` | 2 | 2 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000030116` | 0 | 0 | 0 | 5 | True | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000031727` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000031739` | 1 | 1 | 0 | 0 | False | ukpn_secondary_postcode_area | powerflow_not_converged, v_min_below_configured_minimum |
| `phase3_9_secondary_area:LPN-S000000031954` | 0 | 0 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000032040` | 0 | 0 | 0 | 0 | False | ukpn_secondary_postcode_area | line_loading_above_base_threshold;trafo_loading_above_base_threshold |
| `phase3_9_secondary_area:LPN-S000000034218` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000034548` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000040167` | 1 | 1 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000050264` | 2 | 2 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000060457` | 0 | 0 | 0 | 0 | False | ukpn_secondary_postcode_area | powerflow_not_converged, v_min_below_configured_minimum;line_loading_above_base_threshold;trafo_loading_above_base_threshold |
| `phase3_9_secondary_area:LPN-S000000061733` | 2 | 2 | 0 | 3 | False | ukpn_secondary_postcode_area | v_min_below_configured_minimum |
| `phase3_9_secondary_area:LPN-S000000070022` | 0 | 0 | 0 | 0 | False | ukpn_secondary_postcode_area | powerflow_not_converged, v_min_below_configured_minimum;line_loading_above_base_threshold;trafo_loading_above_base_threshold |
| `phase3_9_secondary_area:LPN-S000000081149` | 2 | 2 | 0 | 5 | False | ukpn_secondary_postcode_area |  |
| `phase3_9_secondary_area:LPN-S000000090708` | 2 | 2 | 0 | 0 | False | ukpn_secondary_postcode_area | powerflow_not_converged, v_min_below_configured_minimum |
