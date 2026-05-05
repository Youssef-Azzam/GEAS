# Phase 3.9 Label-Bank Readiness

- Verdict: `SMALL_LABEL_BANK_ALLOWED`
- Full label bank: `FULL_LABEL_BANK_BLOCKED`
- GNN: `GNN_BLOCKED`
- Phase 3.9 snapshot: `phase39_small_label_bank_020`
- Phase 4 snapshot: `phase4_phase39_small_label_bank_001`
- QA-pass topology candidates: 63
- Public-EV-bearing QA-pass candidates: 48
- Used topology candidates: 20
- Used secondary areas: 13
- Scenarios: 80
- Clean label steps: 3840
- Invalid/nonconverged label steps: 0
- Violating scenarios: 22
- Violating solver steps: 214
- Active public-EV rows: 2688
- Active public-EV stations: 14
- Public-EV high pressure allowed: False

## Allowed Scope

- Only qa_pass=True Phase 3.9 candidates were consumed.
- base_no_ev remains EV-clean.
- public_ev_pressure_low is positive and public_ev_pressure_medium exceeds low.
- Nonconverged labels are absent or would be marked invalid/excluded.
- Line loading formula and critical element attribution passed audit.
- topology_candidate_id, candidate_type, secondary_area_id, and scenario_family are preserved in label outputs.

## Full Label-Bank Blockers

- This run covers a capped 20-candidate / 13-secondary-area Phase 4 slice, not London-wide topology diversity.
- High public-EV pressure remains excluded because selected high-EV topology has no QA-passing candidate.
- External validation remains pilot-level; full UKPN/Six UK LV/CIGRE/UKGDS validation is not complete.
- Central dense / meshed LV areas are represented only as limited caveated RNM-lite radial approximations.
- Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 limitations remain gated.

## GNN Blockers

- The label set is still a small gated expansion, not a serious label bank.
- Topology diversity and high-public-EV stress coverage are insufficient for robust training.
- External validation is incomplete.
- Operational approval dimensions remain caveated and out of scope for regression labels.

## Caveats

- Small expansion only; not a full label bank.
- High public-EV pressure excluded because no selected high-EV topology passed the gate.
- Representative RNM-lite topology is not exact hidden UKPN LV cable truth.
- External validation is still pilot-level; full UKPN/Six UK LV/CIGRE/UKGDS validation is not complete.
- Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain gated limitations.
