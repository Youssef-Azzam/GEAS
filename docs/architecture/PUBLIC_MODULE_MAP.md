# Public Module Map

This file defines how the current implementation should be reorganized for the GitHub-ready source package. It is a migration map, not a claim that the current workspace already has this layout.

## Target Layout

```text
apps/
  dashboard/
  advisory_api/
  final_twin_support/
  evside_bridge/
  opf_worker/

packages/
  grid_advisory/
    contracts/
    domain/
    policy/
    models/
    fallback/
    persistence/
    data_access/
  surrogate_runtime/

pipelines/
  data_ingestion/
  scenario_generation/
  model_training/
  model_evaluation/
  artifact_packaging/
```

## Current-to-Target Mapping

| Current Location | Target Location | Rule |
|---|---|---|
| `dashboard/` | `apps/dashboard/` | keep React/Vite app intact; exclude `dist`, `node_modules`, and `public/data` |
| `implementation_root/advisory_service/app.py` | `apps/advisory_api/` | FastAPI entrypoint only |
| `implementation_root/advisory_service/service.py` | `apps/advisory_api/` + `packages/grid_advisory/policy/` | route orchestration stays in app; policy logic moves to package |
| `implementation_root/advisory_service/schemas.py` | `packages/grid_advisory/contracts/` | canonical Pydantic API contracts |
| `implementation_root/advisory_service/schema_registry.py` | `packages/grid_advisory/contracts/` | schema version registry |
| `implementation_root/advisory_service/policy_engine.py` | `packages/grid_advisory/policy/` | verdict and routing policy |
| `implementation_root/advisory_service/physics_gate.py` | `packages/grid_advisory/policy/` | physics gate logic |
| `implementation_root/advisory_service/reason_codes.py` | `packages/grid_advisory/policy/` | stable reason-code vocabulary |
| `implementation_root/advisory_service/model_registry.py` | `packages/grid_advisory/models/` | model manifest and promotion policy |
| `implementation_root/advisory_service/model_promotion.py` | `packages/grid_advisory/models/` | promotion thresholds and validation |
| `implementation_root/advisory_service/surrogate_adapters.py` | `packages/surrogate_runtime/` | checkpoint loading and inference adapters |
| `implementation_root/advisory_service/feature_builder.py` | `packages/surrogate_runtime/` | training-compatible tensor builders |
| `implementation_root/advisory_service/uq_ood.py` | `packages/grid_advisory/models/` | UQ/OOD gates tied to model manifests |
| `implementation_root/advisory_service/fallback_engine.py` | `packages/grid_advisory/fallback/` | fallback routing policy and result contracts |
| `implementation_root/advisory_service/opf_adapter.py` | `packages/grid_advisory/fallback/` | OPF input/output normalization |
| `implementation_root/advisory_service/opf_worker.py` | `apps/opf_worker/` | worker process entrypoint |
| `implementation_root/advisory_service/job_queue.py` | `packages/grid_advisory/fallback/` | queue abstraction |
| `implementation_root/advisory_service/job_store.py` | `packages/grid_advisory/persistence/` | persisted job records |
| `implementation_root/advisory_service/audit_log.py` | `packages/grid_advisory/persistence/` | append-only evaluation audit |
| `implementation_root/advisory_service/config.py` | `packages/grid_advisory/data_access/` + app config | environment-driven runtime settings |
| `scripts/serve_pf_surrogate_dashboard.py` | `apps/final_twin_support/` | support API entrypoint |
| `src/evside_advisory_bridge/` | `apps/evside_bridge/` | EV-side recommendation API and contracts |
| `src/grid_advisory/` | `packages/grid_advisory/` | preserve useful package code; reconcile with advisory service modules |
| `implementation_root/surrogate/` | `packages/surrogate_runtime/` or `pipelines/model_training/` | split runtime-safe code from training-only code |
| `scripts/build_*training*` | `pipelines/model_training/` | training and notebook builders |
| `scripts/evaluate_*` | `pipelines/model_evaluation/` | evaluation-only scripts |
| `scripts/build_*payload*`, `scripts/build_*manifest*` | `pipelines/artifact_packaging/` | generated artifact/package builders |
| `scripts/audit_*` | `pipelines/artifact_packaging/` or `scripts/dev/` | keep only reusable public audits |
| `scripts/archive/*` | `scripts/archive/` | archive and checksum utilities |

## Archive-Only or Excluded

These paths should not be copied into the GitHub source package unless a specific file is converted into clean public documentation:

- `data/`
- `outputs/`
- `archive/`
- `archive thesis/`
- `dashboard_dist/`
- `dashboard_visual_evidence/`
- `implementation_root/reports/`
- browser profiles and Chrome/Playwright traces;
- local deployment bundles;
- private handoff reports;
- notebook outputs with embedded paths, secrets, or large data;
- generated PDFs, posters, screenshots, and evidence images unless intentionally selected for docs.

## Migration Rule

Move code only after the new package boundary has tests. During transition, compatibility wrappers may remain in the old locations, but the public imports should point to `apps` and `packages`.
