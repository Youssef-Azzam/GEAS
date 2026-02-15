# Phase 3.9 Small Label-Bank Expansion Design

- Selected secondary areas: 20
- Area limit policy: 20 secondary areas selected; not full London.
- High-public-EV policy: High public-EV pressure is excluded unless a generated topology candidate for that area passes Phase 3.9 QA.

## Bucket Counts

- `low_public_ev`: 5
- `moderate_public_ev`: 5
- `no_public_ev_baseline_control`: 4
- `line_constrained_probe`: 2
- `transformer_constrained_probe`: 2
- `central_dense_caveat_limited`: 1
- `fallback_diversity_fill`: 1

## Selected Areas

| Secondary area | EV count | Rating source | Central dense | Historical QA-pass candidates | Bucket | Reason |
| --- | ---: | --- | --- | ---: | --- | --- |
| `phase3_9_secondary_area:LPN-S000000030116` | 0 | ukpn_secondary_postcode_area | True | 20 | `central_dense_caveat_limited` | Limited central-dense representative radial caveat coverage; selected only where prior Phase 3.9 QA evidence exists and the caveat will remain explicit. |
| `phase3_9_secondary_area:LPN-S000000011044` | 0 | ukpn_secondary_postcode_area | False | 20 | `no_public_ev_baseline_control` | No-public-EV control area for base/current scenario separation. |
| `phase3_9_secondary_area:LPN-S000000032040` | 0 | ukpn_secondary_postcode_area | False | 0 | `no_public_ev_baseline_control` | No-public-EV control area for base/current scenario separation. |
| `phase3_9_secondary_area:LPN-S000000031954` | 0 | ukpn_secondary_postcode_area | False | 0 | `no_public_ev_baseline_control` | No-public-EV control area for base/current scenario separation. |
| `phase3_9_secondary_area:LPN-S000000060457` | 0 | ukpn_secondary_postcode_area | False | 0 | `no_public_ev_baseline_control` | No-public-EV control area for base/current scenario separation. |
| `phase3_9_secondary_area:LPN-S000000034218` | 1 | ukpn_secondary_postcode_area | False | 5 | `low_public_ev` | Low public-EV count with manageable topology metadata. |
| `phase3_9_secondary_area:LPN-S000000031727` | 1 | ukpn_secondary_postcode_area | False | 5 | `low_public_ev` | Low public-EV count with manageable topology metadata. |
| `phase3_9_secondary_area:LPN-S000000011742` | 1 | ukpn_secondary_postcode_area | False | 5 | `low_public_ev` | Low public-EV count with manageable topology metadata. |
| `phase3_9_secondary_area:LPN-S000000034548` | 1 | ukpn_secondary_postcode_area | False | 5 | `low_public_ev` | Low public-EV count with manageable topology metadata. |
| `phase3_9_secondary_area:LPN-S000000011570` | 1 | ukpn_secondary_postcode_area | False | 5 | `low_public_ev` | Low public-EV count with manageable topology metadata. |
| `phase3_9_secondary_area:LPN-S000000090708` | 2 | ukpn_secondary_postcode_area | False | 0 | `moderate_public_ev` | Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise. |
| `phase3_9_secondary_area:LPN-S000000010265` | 2 | ukpn_secondary_postcode_area | False | 0 | `moderate_public_ev` | Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise. |
| `phase3_9_secondary_area:LPN-S000000022271` | 2 | ukpn_secondary_postcode_area | False | 0 | `moderate_public_ev` | Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise. |
| `phase3_9_secondary_area:LPN-S000000081149` | 2 | ukpn_secondary_postcode_area | False | 0 | `moderate_public_ev` | Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise. |
| `phase3_9_secondary_area:LPN-S000000061733` | 2 | ukpn_secondary_postcode_area | False | 0 | `moderate_public_ev` | Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise. |
| `phase3_9_secondary_area:LPN-S000000011666` | 1 | ukpn_secondary_postcode_area | False | 0 | `transformer_constrained_probe` | Transformer-constrained probe selected from high utilisation, low rating headroom, or prior transformer overload evidence. |
| `phase3_9_secondary_area:LPN-S000000050264` | 1 | ukpn_secondary_postcode_area | False | 5 | `transformer_constrained_probe` | Transformer-constrained probe selected from high utilisation, low rating headroom, or prior transformer overload evidence. |
| `phase3_9_secondary_area:LPN-S000000031739` | 1 | ukpn_secondary_postcode_area | False | 0 | `line_constrained_probe` | Line-constrained probe selected from prior line-loading evidence or high road/building complexity. |
| `phase3_9_secondary_area:LPN-S000000040167` | 1 | ukpn_secondary_postcode_area | False | 5 | `line_constrained_probe` | Line-constrained probe selected from prior line-loading evidence or high road/building complexity. |
| `phase3_9_secondary_area:LPN-S000000070022` | 0 | ukpn_secondary_postcode_area | False | 0 | `fallback_diversity_fill` | Fallback fill to reach the minimum 20-area small-expansion design without using full London. |
