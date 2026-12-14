# Phase 3.9 / Phase 4 Small Label-Bank Audit

- Verdict: `SMALL_LABEL_BANK_PASS_WITH_CAVEATS`
- Data Quality Score: 92/100
- Phase 3.9 snapshot: `phase39_small_label_bank_020`
- Phase 4 snapshot: `phase4_phase39_small_label_bank_001`
- Scenarios: 80
- Used topology candidates: 20
- Used secondary areas: 13
- Clean label steps: 3840
- Invalid label steps: 0
- Violating scenarios: 22
- Violating solver steps: 214

## Checks

- Base no-EV purity: `True`
- Public-EV scenario ordering: `True`
- Public-EV profile diversity: `True`
- Nonconvergence semantics: `True`
- Line loading formula: `True`
- Critical element attribution: `True`
- Identity preservation: `True`
- Caveats preservation: `True`

## Scenario Families

- `base_no_ev`: 20
- `current_known_ev`: 20
- `public_ev_pressure_low`: 20
- `public_ev_pressure_medium`: 20

## Public EV Loads

- `base_no_ev`: 0.000 kW
- `current_known_ev`: 0.000 kW
- `public_ev_pressure_low`: 3431.691 kW
- `public_ev_pressure_medium`: 6384.706 kW

## Caveats

- Small expansion only; not a full label bank.
- High public-EV pressure excluded because no selected high-EV topology passed the gate.
- Representative RNM-lite topology is not exact hidden UKPN LV cable truth.
- External validation is still pilot-level; full UKPN/Six UK LV/CIGRE/UKGDS validation is not complete.
- Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain gated limitations.
