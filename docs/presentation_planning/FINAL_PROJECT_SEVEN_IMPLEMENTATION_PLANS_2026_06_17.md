# Final Project Seven Implementation Plans

Date: 2026-06-17

Status: Historical planning baseline; implementation status updated on 2026-06-19

## 2026-06-19 Implementation Status

This file preserves the original seven-plan specification. It is no longer the
authoritative source for completion percentages.

| Plan | Current implementation status | Remaining truth boundary |
| --- | --- | --- |
| 1. Scenario truth | Implemented | Some historical source roots are unavailable locally |
| 2. Dashboard coverage | Implemented for the current Final Twin payload | Historical support artifacts remain incomplete |
| 3. Advisory promotion | Implemented with persistence and fail-closed routing | PF checkpoint remains provisional, not finally approved |
| 4. Model stack | Training/package pipeline implemented | Ultimate candidate failed its promotion gates |
| 5. OPF/AC-PF fallback | Runtime, worker, persistence, overlays, and UI implemented | No node/edge heatmaps; validated physics may still reject exact proposals |
| 6. Station sessions | ETL, API, UI, and diagnostics implemented | Zero observed rows have a proven station/scenario/time join, so no ledger is fabricated |
| 7. EV-side recommendation | API, live MaskablePPO checkpoint, replay/portable fallback, crosswalk, and UI implemented | Only 4 of 73 actions currently map deterministically to dashboard stations |

Current authoritative reports:

- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_PROJECT_COMPLETION_GAP_AND_TEST_AUDIT_2026_06_19.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_OPF_FALLBACK_AND_OVERLAY_PLAN.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_STATION_SESSION_LEDGER_EXPORT_REPORT.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_EVSIDE_RL_LIVE_INTEGRATION_PLAN.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/DIGITALOCEAN_DEPLOYMENT_AND_COST_PLAN_2026_06_19.md`

Scope: Smart Grid EV Advisory Digital Twin, `/final-twin`, advisory runtime, PF/OPF fallback, models, session data, and EV-side RL linkage.

Source inputs reviewed:

- `docs/presentation_planning/FINAL_PROJECT_COMPLETION_AND_SCENARIO_TRUTH_MATRIX_2026_06_17.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_DATA_AUDIT_EXECUTIVE_SUMMARY.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_DASHBOARD_DATA_CONTRACT_V1.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_CHART_READINESS_AUDIT.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_ADVISORY_DATA_TRUTH_AUDIT.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_PRD3_LIVE_STATION_ADVISORY_REPORT.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_STATION_SESSION_TRUTH_AUDIT.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_DATA_VERSION_LINEAGE.md`
- `data/project_intelligence/claim_ledger.csv`
- `data/project_intelligence/final_twin_*`
- `dashboard/src/components/FinalTwin/*`
- `dashboard/src/data/loadFinalTwin.js`
- `dashboard/src/data/advisoryApi.js`
- `scripts/serve_pf_surrogate_dashboard.py`
- `scripts/build_final_twin_advisory_snapshot_bridge.py`
- `scripts/build_station_session_timeline.py`
- `implementation_root/advisory_service/*`
- `src/grid_advisory/*`

Note: the user said "OBF". This plan interprets that as the existing OPF/AC-PF physics fallback layer, because the project files and docs consistently refer to PF, OPF, AC-PF, and AC-OPF.

## Plan 1: Dashboard Source Truth, Scenario Sorting, And Demo-Safe UX

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Role shell, source chips, compact IDs, video mode | 82% | 18% |
| Scenario truth grouping and final selector behavior | 35% | 65% |
| Overall Plan 1 | 70% | 30% |

### Problem

Technical version: `/final-twin` has a role-based UI and source chips, but scenario and region selection still depends on mixed metadata from static V3 bundles, support API state, advisory snapshot bridge state, and scenario summaries. The dashboard can now display compact region IDs, but it does not yet expose a first-class `scenario_truth_status` that separates support-backed solved PF, summary-only PF, static topology, proxy/soft PF, OPF proxy, and invalid/unsolved scenarios.

Plain version: the dashboard looks much better, but it still needs a clear "this scenario is fully ready" label. Right now, a user can pick scenarios that look similar in the dropdown even though some have full solved data and others are only static or partial.

### Problem Details

Already implemented:

- Role-based shell for Grid Operator, EV Operator, and Admin.
- Compact region dropdown labels like `LPN-S006019`.
- Golden demo routes.
- Source chips and clean video mode.
- Data contract reports and chart readiness audits.

Exactly missing:

- A generated scenario truth index.
- Selector grouping: Solved PF first, then summary-only, then proxy/static/unsolved.
- A dashboard-visible status for whether a scenario can support charts, station advisory, OPF overlay, and final evidence.
- A "demo ready" selector filter.
- A clean visual distinction between final demo-ready scenarios and exploratory/raw scenarios.

### Prerequisites

- Existing V3 physical bundle: `dashboard/public/data/final-twin-v3`.
- Existing dashboard loaders: `dashboard/src/data/loadFinalTwin.js`.
- Existing support API: `scripts/serve_pf_surrogate_dashboard.py`.
- Existing snapshot bridge: `data/project_intelligence/final_twin_advisory_snapshot_bridge.json`.
- Existing demo presets: `dashboard/src/components/FinalTwin/DemoPresetResolver.js`.
- Plan 2 should provide the support API scenario truth endpoint, or Plan 1 should read a static generated JSON file until that endpoint exists.

### Requirements

Functional requirements:

- FR-1: The dashboard MUST display every region using compact labels such as `LPN-S006019`.
- FR-2: The dashboard MUST sort regions by LPN numeric order.
- FR-3: The dashboard MUST classify scenarios into `solved_pf_support_backed`, `solved_pf_summary_only`, `opf_proxy_control`, `static_topology_only`, `soft_or_proxy_pf`, and `unsolved_or_invalid_pf`.
- FR-4: Scenario dropdowns MUST show solved/support-backed scenarios first.
- FR-5: Scenario dropdowns MUST preserve the full `scenario_id` internally for support API calls.
- FR-6: Grid charts MUST render only when the selected scenario is solved/support-backed or has a documented summary fallback.
- FR-7: EV advisory controls MUST show whether the selected scenario has advisory context.
- FR-8: Removed by owner decision on 2026-06-17. Plan 1 no longer carries a video-specific functional requirement; the remaining work is scenario/source truth, sorting, and demo-safe selection.

Non-functional requirements:

- NFR-1: Region and scenario selection MUST remain responsive under the full region index.
- NFR-2: URL state MUST remain shareable and deterministic.
- NFR-3: Data labels MUST be understandable to non-developers.
- NFR-4: The selector MUST not trigger large support API fetches just to render the dropdown.
- NFR-5: Raw IDs MUST remain copyable in Admin/raw views.

### Objective

Implement a dashboard scenario truth layer that makes the default UI demo-safe and source-truth-safe: solved first, static/proxy/unsolved clearly separated, full IDs retained internally, and charts/advisory controls gated by explicit truth status.

### Developer Implementation Plan

Design patterns:

- Registry pattern: central `scenarioTruthRegistry` maps raw metadata to user-facing status.
- Strategy pattern: separate classifier strategies for V3 physical, empirical-balanced, support API, and advisory bridge.
- Factory pattern: `ScenarioOptionFactory` builds dropdown rows from raw scenario plus truth metadata.
- Adapter pattern: normalize static bundle metadata and support API coverage into one frontend contract.

Files to create:

- `dashboard/src/components/FinalTwin/scenarioTruth.js`
- `dashboard/src/components/FinalTwin/ScenarioTruthChip.jsx`
- `data/project_intelligence/final_twin_scenario_truth_index.json`
- `scripts/build_final_twin_scenario_truth_index.py`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_SCENARIO_TRUTH_INDEX_REPORT.md`

Files to modify:

- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`
- `dashboard/src/components/FinalTwin/DemoPresetResolver.js`
- `dashboard/src/data/loadFinalTwin.js`
- `dashboard/src/components/FinalTwin/dataTruth.js`

Algorithm:

1. Read `scenario_index.json`, per-region `scenarios.json`, advisory snapshot bridge, support payload inventory, and OPF overlay inventory if present.
2. For each scenario, calculate:
   - `has_full_scenario_id`
   - `pf_converged`
   - `label_valid`
   - `has_finite_voltage`
   - `has_finite_loading`
   - `support_payload_available`
   - `advisory_context_available`
   - `opf_overlay_available`
   - `static_topology_only`
3. Assign `scenario_truth_status` using deterministic priority:
   - if invalid labels or nonconverged: `unsolved_or_invalid_pf`
   - else if support payload and valid PF labels: `solved_pf_support_backed`
   - else if valid scenario summary only: `solved_pf_summary_only`
   - else if family includes OPF/proxy/control: `opf_proxy_control`
   - else if topology exists without PF: `static_topology_only`
   - else `soft_or_proxy_pf`
4. Emit JSON and CSV.
5. Load status in frontend at startup.
6. Sort scenario options by truth status priority, then severity, then family.
7. Add `ScenarioTruthChip` next to dropdown and chart panels.
8. Update demo presets to point only to `demo_ready=true` rows.

Acceptance tests:

- Selecting `LPN-S006019` shows `boundary_safe_2` as support-backed for the golden route.
- Static-only scenarios do not render blank solved PF charts.
- Full scenario IDs remain in URLs and API requests.
- Video mode contains no raw `phase3_9_secondary_area...` wall text in the selector.

## Plan 2: PF Support API Scenario Coverage And Resolver

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Support API object/detail/station trace endpoints | 70% | 30% |
| Scenario resolver and coverage status | 45% | 55% |
| Overall Plan 2 | 60% | 40% |

### Problem

Technical version: the support API can serve PF surrogate data, station traces, and object detail, but it does not yet provide a complete scenario coverage contract that tells the frontend whether a selected scenario has detailed PF chunks, summary-only labels, missing chunks, or invalid/nonconverged labels. Some chart failures are still discovered late by failed fetches.

Plain version: the backend can answer many questions, but the dashboard still has to guess whether a scenario has enough data. We need the backend to say clearly: "this scenario is ready", "this one is only summary", or "this one cannot run".

### Problem Details

Already implemented:

- `scripts/serve_pf_surrogate_dashboard.py` serves support API.
- Station trace endpoint exists.
- Advisory context endpoint exists.
- Scenario load loading exists through `loadFinalTwinScenarioLoadForBundle`.

Exactly missing:

- `/api/pf-surrogate/scenario-coverage` endpoint.
- Per-scenario chunk availability report.
- Explicit short-scenario resolver endpoint.
- Standard typed error responses for unresolved/ambiguous scenario IDs.
- Coverage cache so dashboard does not flood the server.

### Prerequisites

- V3 physical bundle in dashboard/public and/or archive dashboard bundle.
- Current support API static root and auth behavior.
- `safeFinalTwinChunkName` logic in `dashboard/src/data/loadFinalTwin.js`.
- Scenario truth index from Plan 1, or Plan 2 can build it first.

### Requirements

Functional requirements:

- FR-1: Support API MUST resolve full `scenario_id` to itself.
- FR-2: Support API MUST resolve short scenario family names only when unambiguous in selected region.
- FR-3: Support API MUST return ambiguity count and candidate IDs when ambiguous.
- FR-4: Support API MUST expose per-scenario `support_payload_available`.
- FR-5: Support API MUST expose chunk status for injections, PF buses, and PF edges.
- FR-6: Support API MUST expose `pf_converged`, `label_valid`, `qa_pass`, and invalid reasons when available.
- FR-7: Support API MUST expose whether advisory context is mapped.
- FR-8: Frontend MUST consume this endpoint for chart empty states and scenario chips.

Non-functional requirements:

- NFR-1: Coverage endpoint SHOULD respond in under 500 ms for one region.
- NFR-2: Full-dataset coverage generation MAY be offline/static, not computed per browser request.
- NFR-3: Endpoint MUST not mutate raw data.
- NFR-4: Endpoint SHOULD use cached manifests instead of scanning disk repeatedly.

### Objective

Make PF support data discoverable before the dashboard tries to chart it, and make scenario resolution deterministic.

### Developer Implementation Plan

Design patterns:

- Repository pattern: `ScenarioCoverageRepository` loads static/cached coverage.
- Resolver pattern: `ScenarioIdResolver` maps short names to full IDs.
- Cache-aside pattern: compute once, refresh on file mtime change.
- Typed Result pattern: return `{status, data, error}` rather than raw exceptions.

Files to create:

- `scripts/build_pf_support_coverage_index.py`
- `data/project_intelligence/final_twin_pf_support_coverage.json`
- `data/project_intelligence/final_twin_pf_support_coverage.csv`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_PF_SUPPORT_COVERAGE_REPORT.md`

Files to modify:

- `scripts/serve_pf_surrogate_dashboard.py`
- `dashboard/src/data/loadFinalTwin.js`
- `dashboard/src/components/FinalTwin/dataTruth.js`
- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`

Algorithm:

1. Offline builder scans V3 physical bundle:
   - `scenario_index.json`
   - per-region `scenarios.json`
   - per-region `scenario-loads/*.json`
   - chunked detail endpoints if present.
2. For each scenario, record:
   - exact full ID
   - safe chunk name
   - region key
   - scenario family
   - chunk paths and row counts
   - finite value counts for voltage/loading/load
3. Support API loads this coverage file at startup.
4. Add endpoints:
   - `GET /api/pf-surrogate/areas/{region}/scenario-resolve?scenario=...`
   - `GET /api/pf-surrogate/areas/{region}/scenarios/{scenario_id}/coverage`
   - `GET /api/pf-surrogate/coverage/summary`
5. Frontend calls coverage endpoint after region/scenario change.
6. Use coverage result for:
   - chart source chips
   - empty states
   - scenario dropdown grouping
   - advisory run eligibility.

Acceptance tests:

- Short `boundary_safe_2` resolves to the golden full scenario in `LPN-S006019`.
- Ambiguous short family returns candidate list.
- Missing support payload returns `status=summary_only`, not a failed chart.

## Plan 3: Advisory Runtime Real Model Promotion And Result Persistence

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Advisory API endpoints and live selected-station request | 65% | 35% |
| Real model promotion and persisted result history | 30% | 70% |
| Overall Plan 3 | 55% | 45% |

### Problem

Technical version: the advisory runtime can evaluate a selected station/scenario proposal and return an audit ID, but the current runtime may still label the adapter as `mock model`. The service needs a promoted model registry entry, source-aware policy execution, persisted selected-station advisory results, and a clean separation between live model, physics fallback, and fixtures.

Plain version: the advisory service is alive and can run. But for the final project, it needs to use the real promoted model or the physics fallback, not a demo/mock adapter, and it should save the result so the dashboard can show it later.

### Problem Details

Already implemented:

- `implementation_root/advisory_service` runtime service.
- `/health`, `/v1/models/active`, `/v1/proposals/evaluate`.
- Selected station proposal mapper in dashboard.
- Snapshot bridge for golden route.
- Audit ID returned in live test.

Exactly missing:

- Real promoted model checkpoint and manifest in `outputs/advisory/model_registry`.
- Model promotion gate that blocks unsafe checkpoints.
- Runtime persistence of selected station/scenario results.
- Result lookup endpoint by audit ID and by station/scenario.
- Clear status if runtime uses mock, surrogate, OPF fallback, or fixture.

### Prerequisites

- Plan 2 coverage resolver.
- Plan 4 model promotion package.
- Plan 5 fallback engine contract.
- Existing advisory service modules:
  - `model_registry.py`
  - `surrogate_adapters.py`
  - `uq_ood.py`
  - `physics_gate.py`
  - `policy_engine.py`
  - `service.py`
  - `schemas.py`
  - `persistence/models.py`

### Requirements

Functional requirements:

- FR-1: Advisory runtime MUST expose active model source as `mock`, `surrogate`, `physics_fallback`, or `fixture`.
- FR-2: Advisory runtime MUST reject or escalate requests when model UQ/OOD gates fail.
- FR-3: Advisory runtime MUST persist every live selected-station evaluation with audit ID.
- FR-4: Dashboard MUST show audit ID and source kind after live evaluation.
- FR-5: Dashboard MUST keep fixture examples visually separate from live evaluations.
- FR-6: Admin MUST inspect raw request/response.
- FR-7: Service MUST expose a result lookup endpoint.
- FR-8: Service MUST support model manifest lookup.

Non-functional requirements:

- NFR-1: Runtime responses SHOULD complete quickly when surrogate path is valid.
- NFR-2: Fallback path MAY be slower and MUST be labeled.
- NFR-3: Audit records MUST be reproducible and append-only.
- NFR-4: Model source labels MUST be impossible to confuse with fixture labels.
- NFR-5: API contracts MUST remain backward-compatible with current dashboard calls.

### Objective

Turn the advisory runtime from "live service with mock/model adapter possible" into a source-aware advisory service that can run real promoted models, escalate to OPF/AC-PF fallback, persist results, and return auditable outputs.

### Developer Implementation Plan

Design patterns:

- Adapter pattern: one adapter per model/fallback source.
- Policy chain pattern: request -> feature builder -> model -> UQ/OOD -> policy -> counter-offer.
- Registry pattern: model registry controls active checkpoint.
- Command pattern: advisory evaluation is a persisted command with audit ID.
- State machine: `received -> mapped -> evaluated -> gated -> approved/rejected/escalated -> persisted`.

Files to create:

- `implementation_root/advisory_service/evaluation_store.py`
- `implementation_root/advisory_service/model_promotion.py`
- `outputs/advisory/model_registry/<model_id>/manifest.json`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_ADVISORY_MODEL_PROMOTION_PLAN.md`

Files to modify:

- `implementation_root/advisory_service/schemas.py`
- `implementation_root/advisory_service/service.py`
- `implementation_root/advisory_service/model_registry.py`
- `implementation_root/advisory_service/surrogate_adapters.py`
- `implementation_root/advisory_service/physics_gate.py`
- `implementation_root/advisory_service/persistence/models.py`
- `implementation_root/advisory_service/persistence/repositories.py`
- `dashboard/src/data/advisoryApi.js`
- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`

Algorithm:

1. Define model manifest schema:
   - `model_id`
   - `model_type`
   - `training_dataset`
   - `metrics`
   - `false_safe_rate`
   - `uq_calibration`
   - `ood_method`
   - `promotion_status`
2. Add promotion validator:
   - reject if false-safe exceeds threshold
   - reject if missing UQ/OOD
   - reject if test split is leaky
3. Update `model_registry.py` to select only `promotion_status=approved`.
4. Update `surrogate_adapters.py` to load approved checkpoint.
5. If no approved model, return `mock_model` or `fallback_required` explicitly.
6. Persist evaluation request/response to DB or audit JSONL.
7. Add `GET /v1/proposals/{audit_id}` and optional query by station/scenario.
8. Dashboard fetches and displays persisted result if available.

Acceptance tests:

- A fixture request is labeled fixture.
- A live request with mock adapter is labeled `Live API / mock model`.
- A live request with promoted model is labeled `Live API / promoted surrogate`.
- Failed UQ/OOD escalates to fallback or returns a clear blocker.
- Audit ID can be looked up after page reload.

## Plan 4: Model Stack Completion, From Proof Model To Ultimate Surrogate

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Proof-of-workflow GNN | 80% | 20% |
| Best-start model ready for gated runtime | 45% | 55% |
| Ultimate final surrogate | 15% | 85% |
| Overall Plan 4 | 45% | 55% |

### Problem

Technical version: the project has a proof model and documented metrics, including `circuit_gnn_h96_l4` at 91.75% test accuracy, 0.752 macro-F1, 94.62% violation recall, and 0 false-safe in test. However, the final runtime advisory service needs two more layers: a best-start promoted model with UQ/OOD gating, and an ultimate model trained on cleaned V3 empirical-balanced data with final false-safe and calibration thresholds.

Plain version: we proved that the model workflow works. Now we need the reliable version that can start being used safely, and then the final stronger version that we can call the main advisory model.

### Problem Details

Already implemented:

- Local1000 proof model results.
- Temporal surrogate evidence exists in claim ledger.
- V3 empirical-balanced training data exists.
- Notebook/script infrastructure exists for training.

Exactly missing:

- Clean scenario splits/views for production, stress, boundary, and deployment.
- Model registry-ready artifact for best-start model.
- UQ/OOD calibration assets.
- Final model promotion report.
- Runtime adapter for promoted checkpoint.
- Clear distinction between proof, best-start, and ultimate model.

### Prerequisites

- Scenario truth/status index from Plan 1.
- Data cleaning views:
  - `production_proxy_clean`
  - `stress_training_clean`
  - `boundary_near_boost`
  - `deployment_screening_combined`
- Existing training scripts/notebooks:
  - `scripts/build_local1000_gnn_circuitgnn_notebook.py`
  - `scripts/build_temporal_pf_opf_surrogate_notebook.py`
  - `scripts/build_balanced_v3_training_dataset_notebook.py`
  - `scripts/prepare_strict_primary_temporal_dataset.py`
- Advisory model promotion path from Plan 3.

### Requirements

Functional requirements:

- FR-1: Training pipeline MUST build explicit cleaned dataset views.
- FR-2: Training pipeline MUST preserve area-level split integrity.
- FR-3: Training pipeline MUST report three-class and binary SAFE-vs-nonSAFE metrics.
- FR-4: Training pipeline MUST report false-safe rate.
- FR-5: Training pipeline MUST report NEAR recall/F1 separately.
- FR-6: Model package MUST include UQ/OOD calibration artifacts.
- FR-7: Model package MUST include manifest compatible with advisory service.
- FR-8: Promotion gate MUST distinguish proof, best-start, and ultimate models.

Non-functional requirements:

- NFR-1: Training MUST be reproducible from manifest and random seed.
- NFR-2: Artifacts MUST be versioned and immutable after promotion.
- NFR-3: Evaluation MUST be non-leaky by area.
- NFR-4: Runtime model package SHOULD load without notebook dependencies.
- NFR-5: Training should support CPU smoke mode and GPU full mode.

### Objective

Create a three-tier model story:

1. proof model: evidence that workflow works;
2. best-start model: gated runtime candidate;
3. ultimate model: final promoted advisory surrogate with UQ/OOD and low false-safe risk.

### Developer Implementation Plan

Design patterns:

- Pipeline pattern: clean -> split -> train -> calibrate -> evaluate -> package.
- Strategy pattern: multiple model algorithms under same trainer interface.
- Factory pattern: `ModelCandidateFactory` creates configs for CircuitGNN, MPNN, temporal model, and margin-first model.
- Gate pattern: promotion gate enforces safety metrics.
- Artifact registry pattern: each run emits a model card and manifest.

Files to create:

- `scripts/build_final_model_training_views.py`
- `scripts/train_final_advisory_surrogate.py`
- `scripts/evaluate_final_advisory_surrogate.py`
- `scripts/promote_advisory_model.py`
- `data/project_intelligence/final_model_training_views_report.json`
- `outputs/advisory/model_registry/<model_id>/manifest.json`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_MODEL_STACK_PROMOTION_REPORT.md`

Files to modify:

- `implementation_root/advisory_service/model_registry.py`
- `implementation_root/advisory_service/surrogate_adapters.py`
- `data/project_intelligence/model_ledger.csv`
- `data/project_intelligence/metrics_ledger.csv`

Algorithm:

1. Build cleaned views:
   - remove invalid/nonconverged labels
   - flag synthetic stress
   - keep physical extremes if converged
   - assign sample weights
2. Split by `secondary_area_id`.
3. Train baseline candidates:
   - margin-first hierarchical model
   - circuit GNN
   - edge-aware MPNN
   - temporal model if time-series payload exists
4. Calibrate:
   - temperature scaling for class probabilities
   - conformal intervals for voltage/loading heads
   - OOD embedding distance threshold
5. Evaluate:
   - test accuracy
   - macro-F1
   - NEAR F1
   - violation recall
   - false-safe rate
   - binary SAFE-vs-nonSAFE accuracy
6. Promotion gate:
   - best-start threshold: false-safe below agreed threshold, UQ/OOD present, no leaky split
   - ultimate threshold: stronger NEAR and macro-F1 target plus OPF/fallback validation
7. Package checkpoint with manifest.
8. Register with advisory runtime.

Acceptance tests:

- Model registry rejects missing UQ/OOD artifacts.
- Model registry rejects leaky split reports.
- Best-start model can run through advisory adapter.
- Ultimate model cannot be labeled complete until promotion report exists.

## Plan 5: OPF/AC-PF Fallback Engine And Dashboard Overlay

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| OPF/AC-PF evidence and canary artifacts | 45% | 55% |
| Runtime fallback service integration | 20% | 80% |
| Dashboard overlay integration | 20% | 80% |
| Overall Plan 5 | 30% | 70% |

### Problem

Technical version: OPF/AC-PF evidence exists in project lineage and claim ledger, but `/final-twin` does not yet have a validated OPF overlay manifest or a runtime fallback path that the advisory service can call when the surrogate is unavailable, uncertain, OOD, or scenario data is missing. OPF must be separated from static topology and PF replay.

Plain version: the physics solver should be the backup plan. If the fast model is not safe to trust, the system should fall back to slower but more reliable physics. That backup path is part of the story, but it is not fully wired into the dashboard/service yet.

### Problem Details

Already implemented:

- OPF/AC-PF scripts and canary artifacts exist.
- Claim ledger supports OPF repair workflow with AC PF validation.
- Dashboard has OPF status placeholders.

Exactly missing:

- Fallback service interface.
- Validated OPF overlay manifest.
- Request mapper from advisory proposal to OPF fallback input.
- OPF result schema for dashboard.
- Overlay layer in map/charts.
- Execution policy: when to use model vs fallback.

### Prerequisites

- Plan 2 scenario coverage.
- Plan 3 advisory source-aware runtime.
- Existing scripts:
  - `scripts/run_opf_ac_ev_kaggle_worker.py`
  - `scripts/summarize_opf_ac_ev_readiness.py`
  - `scripts/index_pf_opf_campaign_artifacts.py`
  - `scripts/run_pylovo_v2_limited_phase4_opf_smoke.py`
- Existing advisory modules:
  - `physics_gate.py`
  - `counter_offer.py`
  - `policy_engine.py`

### Requirements

Functional requirements:

- FR-1: Advisory runtime MUST escalate to fallback when surrogate is missing, OOD, high uncertainty, or high severity.
- FR-2: Fallback engine MUST accept a typed selected station/scenario proposal.
- FR-3: Fallback engine MUST return feasibility, allowed kW, repair actions, voltage/loading summaries, and source label.
- FR-4: Dashboard MUST label fallback results as OPF/AC-PF, not surrogate.
- FR-5: Dashboard MUST not show OPF overlays unless a validated overlay exists.
- FR-6: Admin MUST see fallback request/response and runtime duration.
- FR-7: Fallback failures MUST return actionable reasons.

Non-functional requirements:

- NFR-1: Fallback MAY be slower than surrogate and SHOULD be asynchronous for long runs.
- NFR-2: Fallback outputs MUST be reproducible from input manifest.
- NFR-3: OPF overlay data MUST be immutable evidence once published.
- NFR-4: Dashboard MUST remain responsive while fallback is running.
- NFR-5: Fallback MUST not mutate raw V3 data.

### Objective

Make OPF/AC-PF the explicit physics fallback for advisory decisions and a clean dashboard overlay when validated outputs exist.

### Developer Implementation Plan

Design patterns:

- Chain of responsibility: surrogate -> UQ/OOD gate -> OPF fallback -> final policy.
- Adapter pattern: OPF worker output normalized into `FallbackAdvisoryResult`.
- Job queue pattern: long fallback runs can execute asynchronously.
- Overlay registry pattern: dashboard discovers validated overlays by manifest.
- Circuit breaker pattern: fallback service failure returns safe block, not silent approval.

Files to create:

- `implementation_root/advisory_service/fallback_engine.py`
- `implementation_root/advisory_service/opf_adapter.py`
- `scripts/build_opf_overlay_manifest.py`
- `data/project_intelligence/final_twin_opf_overlay_manifest.json`
- `dashboard/src/data/opfOverlayApi.js`
- `dashboard/src/components/FinalTwin/OpfOverlayPanel.jsx`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_OPF_FALLBACK_AND_OVERLAY_PLAN.md`

Files to modify:

- `implementation_root/advisory_service/physics_gate.py`
- `implementation_root/advisory_service/service.py`
- `implementation_root/advisory_service/schemas.py`
- `scripts/serve_pf_surrogate_dashboard.py`
- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`
- `dashboard/src/components/FinalTwin/dataTruth.js`

Algorithm:

1. Define fallback input schema:
   - station
   - area
   - scenario
   - requested kW
   - snapshot/sequence
   - trace context
2. Define fallback decision policy:
   - if promoted surrogate and UQ/OOD pass: use surrogate
   - if no model or uncertain: call fallback
   - if fallback unavailable: reject/cautious with reason
3. Implement OPF adapter:
   - map proposal to solver/worker input
   - normalize result
   - attach source labels
4. Build overlay manifest from completed OPF artifacts.
5. Add dashboard overlay loader.
6. Render overlays only when validated.
7. Add Admin raw request/response panel.

Acceptance tests:

- OOD request escalates to fallback.
- Missing fallback returns safe blocker, not approval.
- Valid overlay appears only when manifest entry exists.
- Dashboard source chip says `OPF/AC-PF fallback`.

## Plan 6: Station Session Ledger Export And Final Session Mode

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Honest Sessions UI | 85% | 15% |
| Real session ledger data layer | 15% | 85% |
| Overall Plan 6 | 50% | 50% |

### Problem

Technical version: the dashboard can show station/PCC or area EV trace evidence, but `station_session_timeline.parquet` does not exist because raw Dundee/session sources do not yet have a proven dashboard station + scenario + 48-step join. Current UI is honest, but the actual observed per-car session layer is missing.

Plain version: we can show the station load trace, but we cannot yet show real individual charging sessions for that station. We need a properly joined session table before we can claim that.

### Problem Details

Already implemented:

- PR-D4 Sessions final mode.
- `scripts/build_station_session_timeline.py` dry-run.
- Session truth audit.
- Admin-only source detail.

Exactly missing:

- Proven station ID crosswalk between Dundee/session data and dashboard station assets.
- Scenario join from session rows to V3 scenario IDs.
- 48-step time index alignment.
- Connector ID mapping.
- Generated `station_session_timeline.parquet`.
- Coverage report showing matched/unmatched rows.

### Prerequisites

- Station asset table from V3 bundle.
- Raw Dundee session tables.
- EV session library.
- Crosswalks or canonical station metadata.
- Scenario truth index from Plan 1.
- Existing script `scripts/build_station_session_timeline.py`.

### Requirements

Functional requirements:

- FR-1: Builder MUST run in dry-run mode without writing output.
- FR-2: Builder MUST only emit rows with proven join keys.
- FR-3: Builder MUST label rows as observed, synthetic, or scenario-derived.
- FR-4: Builder MUST emit unmatched/failure records.
- FR-5: Dashboard MUST use real ledger only when selected station/scenario joins.
- FR-6: Dashboard MUST continue PCC/scenario trace mode when ledger is missing.
- FR-7: Admin MUST see raw session IDs and join diagnostics.

Non-functional requirements:

- NFR-1: Builder MUST not fake rows.
- NFR-2: Builder SHOULD stream or chunk large session inputs.
- NFR-3: Output MUST be reproducible and include source dataset metadata.
- NFR-4: Dashboard MUST not slow down when ledger is absent.

### Objective

Create a real station session data layer, or prove with machine-readable diagnostics why it cannot yet be created.

### Developer Implementation Plan

Design patterns:

- ETL pipeline pattern: extract -> normalize -> join -> validate -> write.
- Crosswalk registry pattern: station/connector/source IDs are resolved through named crosswalks.
- Confidence scoring pattern: every join gets confidence and reason.
- Null object pattern: when ledger is missing, dashboard receives a typed unavailable result.

Files to create:

- `data/digital_twin_outputs/final_twin/station_session_timeline.parquet`
- `data/project_intelligence/final_twin_station_session_join_failures.csv`
- `data/project_intelligence/final_twin_station_session_ledger_report.json`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_STATION_SESSION_LEDGER_EXPORT_REPORT.md`

Files to modify:

- `scripts/build_station_session_timeline.py`
- `scripts/serve_pf_surrogate_dashboard.py`
- `dashboard/src/data/loadFinalTwin.js`
- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`

Algorithm:

1. Load station assets:
   - `station_id`
   - `asset_id`
   - `secondary_area_id`
   - `electrical_node_id`
   - `asset_pcc_synthetic_bus_id`
2. Load raw sessions and session library.
3. Attempt crosswalk joins:
   - station ID exact
   - connector ID exact
   - geographic proximity where allowed
   - canonical metadata ID
4. For each candidate join, assign confidence.
5. Reject joins below confidence threshold.
6. Align sessions to 48 half-hour steps.
7. Attach scenario ID only when scenario/session relationship is proven.
8. Write parquet and failure report.
9. Add support endpoint:
   - `GET /api/pf-surrogate/areas/{region}/stations/{station}/sessions`
10. Dashboard switches from trace-only to ledger mode only when endpoint returns `full_session_ledger`.

Acceptance tests:

- Dry-run creates no parquet.
- Unknown station returns `unavailable`.
- Golden station remains trace-only until real ledger exists.
- If ledger exists, per-car rows show with source labels.

## Plan 7: EV-Side RL Live Recommendation Integration

### Progress Estimate

| Area | Done | Left |
| --- | ---: | ---: |
| Offline/portable RL context | 60% | 40% |
| Dashboard explanation panel | 75% | 25% |
| Live RL API and action mapping | 15% | 85% |
| Overall Plan 7 | 45% | 55% |

### Problem

Technical version: EV-side RL artifacts and portable context exist, and the dashboard explains that RL chooses a station while DigitalTwin supplies grid advisory truth. However, there is no live EV-side recommendation API connected to `/final-twin`, and station action IDs are not fully validated against dashboard station assets and advisory context.

Plain version: the dashboard can explain what the EV-side AI would do, but it is not yet truly asking the EV-side model live: "which station should this EV use now?"

### Problem Details

Already implemented:

- EV-side model cards and replay exports.
- Dashboard RL context panel.
- Role boundary: RL chooses station, DigitalTwin evaluates grid risk.
- Offline/portable package status.

Exactly missing:

- Live EV-side recommendation API.
- Station action-space crosswalk to dashboard station IDs.
- Request/response schema for recommendations.
- Integration with selected advisory result.
- Display of recommendation score, mask reason, and grid risk contribution.
- Closed-loop demo: RL proposes station -> advisory evaluates -> RL/context updates.

### Prerequisites

- EV-side artifacts:
  - `outputs/evside_feeder_rl/model_card.json`
  - `outputs/grid_advisory_replay/*`
  - `outputs/evside_portable_context_exports/*`
- Dashboard station assets and scenario truth.
- Advisory service live evaluation from Plan 3.
- PF/OPF fallback route from Plan 5 for high-risk candidates.

### Requirements

Functional requirements:

- FR-1: EV-side API MUST accept current driver/session/request context.
- FR-2: EV-side API MUST return candidate station IDs, scores, and action availability.
- FR-3: EV-side API MUST identify whether output is live, replay, portable, or unavailable.
- FR-4: Dashboard MUST map RL station action IDs to dashboard station IDs.
- FR-5: Dashboard MUST show grid advisory risk contribution separately from RL score.
- FR-6: Dashboard MUST not claim RL predicts voltage or solves PF.
- FR-7: Advisory result MUST be attachable to the selected/candidate station.
- FR-8: Admin MUST inspect raw RL request/response.

Non-functional requirements:

- NFR-1: Live recommendation call SHOULD complete quickly enough for interactive use.
- NFR-2: If RL API fails, dashboard MUST fall back to offline/portable context label.
- NFR-3: Action masks MUST be explainable.
- NFR-4: Station ID mapping MUST be deterministic and auditable.

### Objective

Close the loop between EV-side station recommendation and DigitalTwin grid advisory without confusing the ownership boundary.

### Developer Implementation Plan

Design patterns:

- Adapter pattern: normalize EV-side model output into dashboard recommendation contract.
- Builder pattern: create `RecommendationRequest` from dashboard state.
- Strategy pattern: live API strategy, replay strategy, portable/offline strategy.
- Crosswalk registry pattern: map RL action IDs to station assets.
- Chain pattern: recommendation -> advisory proposal -> advisory verdict -> UI explanation.

Files to create:

- `implementation_root/evside_service/app.py` or `src/evside_advisory_bridge/api.py`
- `src/evside_advisory_bridge/contracts.py`
- `scripts/build_evside_station_action_crosswalk.py`
- `data/project_intelligence/final_twin_evside_action_crosswalk.csv`
- `dashboard/src/data/evsideApi.js`
- `dashboard/src/components/FinalTwin/EVRecommendationPanel.jsx`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/FINAL_TWIN_EVSIDE_RL_LIVE_INTEGRATION_PLAN.md`

Files to modify:

- `dashboard/src/components/FinalTwin/FinalTwinExplorer.jsx`
- `dashboard/src/components/FinalTwin/dataTruth.js`
- `dashboard/src/data/advisoryApi.js`
- `docker-compose.advisory.yml` if the EV-side API becomes a service.

Algorithm:

1. Build action crosswalk:
   - dashboard station ID
   - asset ID
   - EV-side action ID
   - area ID
   - connector/capacity
   - confidence
2. Define recommendation request:
   - current location or selected station context
   - candidate stations
   - scenario ID
   - time index
   - customer/session features if available
3. Implement recommendation strategies:
   - live API
   - replay file
   - portable/offline context
4. Dashboard calls strategy based on availability.
5. Candidate station is passed to advisory mapper.
6. Display:
   - selected candidate
   - action mask status
   - RL score
   - grid risk contribution
   - advisory verdict/source
7. Admin raw view exposes request/response.

Acceptance tests:

- Offline-only mode shows "portable context pending live integration".
- Live mode maps candidate station to dashboard station.
- Candidate station can run advisory evaluation if scenario context exists.
- UI never says RL solved PF or voltage.

## Cross-Plan Execution Order

| Order | Plan | Why first |
| --- | --- | --- |
| 1 | Plan 1: Scenario truth dashboard layer | Prevents misleading UI and supports every later plan. |
| 2 | Plan 2: PF support coverage/resolver | Gives backend truth to Plan 1 and advisory gating. |
| 3 | Plan 3: Advisory runtime promotion/persistence | Makes selected-station advisory durable and source-aware. |
| 4 | Plan 4: Model stack completion | Supplies promoted model to Plan 3. |
| 5 | Plan 5: OPF/AC-PF fallback | Supplies backup path when Plan 4 is uncertain or missing. |
| 6 | Plan 6: Station session ledger | Adds real session evidence without blocking advisory. |
| 7 | Plan 7: EV-side RL live integration | Completes closed-loop station choice after grid truth is stable. |

## Global Definition Of Done

- No static topology is displayed as solved PF.
- No PCC/area trace is displayed as observed per-car sessions.
- No fixture advisory is displayed as live approval.
- Every selected scenario has a visible truth status.
- Advisory decisions show source: promoted surrogate, OPF/AC-PF fallback, mock/model, fixture, or unavailable.
- The dashboard can produce a clean thesis/demo video without hiding source truth.
- The OPF/AC-PF fallback remains available even after the fast model is promoted.
