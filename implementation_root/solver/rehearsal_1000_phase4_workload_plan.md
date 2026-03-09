# Rehearsal 1000 Phase 4 Workload Plan

- Scenario batch: `phase4_rehearsal_1000_001`
- Phase 3.9 snapshot: `phase39_rehearsal_1000_topology_001`
- Canonical production candidates: 404
- Selected secondary areas: 404
- Excluded non-production/review/fallback/stress rows: 596
- Public-EV-bearing selected candidates: 200
- Depot selected candidates: 1 (depot replay not included in the requested command)
- Families: base_no_ev, current_known_ev, public_ev_pressure_low, public_ev_pressure_medium
- Scenarios: 1616
- Timesteps per scenario: 48
- Expected solver-step rows: 77568
- Expected bus-step rows: 1079424
- Expected line-step rows: 924288
- Expected transformer-step rows: 77568
- Estimated disk: 1.269 GB
- Estimated runtime: 12.9-77.6 minutes
- Checkpoint interval: 100 scenarios (17 chunks)

## Gates

- `qa_pass=True` only.
- `production_eligible=True` only.
- `reinforcement_only` and `stress_only` candidates excluded.
- `public_ev_pressure_high` excluded from production.
- No GNN training and no 10,888-area full run.

## Command

```powershell
python phase4_run_full_scope_scenarios.py `
  --topology-source phase3_9_london_rnm_lite `
  --phase3-9-snapshot-id phase39_rehearsal_1000_topology_001 `
  --selection-file implementation_root/topology/phase3_9/rehearsal_1000_canonical_selection.parquet `
  --scenario-batch-id phase4_rehearsal_1000_001 `
  --families base_no_ev,current_known_ev,public_ev_pressure_low,public_ev_pressure_medium `
  --checkpoint-every-scenarios 100 `
  --resume `
  --write-partitions
```
