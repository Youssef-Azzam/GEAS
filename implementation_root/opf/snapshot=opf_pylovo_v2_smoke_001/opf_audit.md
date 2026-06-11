# OPF PyLoVo v2 Smoke Audit

- Snapshot: `opf_pylovo_v2_smoke_001`
- Verdict: `OPF_SMOKE_PASS_WITH_CAVEATS`
- Case count: 3
- Control variables: 12
- Infeasible count: 0

## Status Counts

- `partially_mitigated_smoke_only`: 3

## Checks

- `only_3_opf_ready_cases_consumed`: `pass`
- `control_variables_used`: `pass`
- `topology_not_altered`: `pass`
- `before_after_reported`: `pass`
- `no_non_opf_cases_consumed`: `pass`

## Caveats

- OPF smoke uses public-EV curtailment only; placeholder time-window/energy constraints are not operational OPF.
