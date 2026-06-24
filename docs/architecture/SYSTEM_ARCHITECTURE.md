# Grid-EV Advisory System Plus Architecture

## Decision

Grid-EV Advisory System Plus uses a modular monolith source architecture with deployable app adapters.

The repository should be one coherent codebase with shared contracts, shared domain models, and explicit internal module boundaries. Runtime deployment may still use multiple Docker containers where different processes are necessary: dashboard, advisory API, support API, EV-side bridge, OPF worker, Redis, and Postgres.

## Goals

- Keep the project understandable enough for academic review and future maintenance.
- Avoid distributed-system complexity in the source architecture.
- Preserve strict safety boundaries between surrogate predictions, exact physics evidence, fixtures, and unavailable data.
- Keep heavy datasets and model artifacts outside GitHub while preserving reproducible restore paths.
- Allow later extraction into microservices only if scaling or team ownership requires it.

## High-Level Architecture

```mermaid
flowchart LR
    UI["Dashboard UI"] --> API["Advisory API"]
    UI --> Support["Final Twin Support API"]
    UI --> EVSide["EV-side Bridge"]

    API --> Policy["Advisory Policy Core"]
    API --> Models["Surrogate Runtime"]
    API --> Registry["Model + Artifact Registry"]
    API --> Audit["Audit / Job Ledger"]
    API --> Queue["Redis Queue"]

    Queue --> Worker["OPF / AC-PF Worker"]
    Worker --> Audit

    Support --> Catalog["Scenario + Station Catalog"]
    Support --> Payloads["PF / Topology Payload Reader"]

    EVSide --> Rec["Recommendation Adapter"]

    Audit --> DB[("Postgres / SQLite")]
    Registry --> Artifacts["Hugging Face / Drive Artifacts"]
    Payloads --> Artifacts
```

## Runtime Components

| Component | Runtime Role | Source Ownership |
|---|---|---|
| Dashboard | Operator UI, charts, scenario selection, demo workflow | `apps/dashboard` |
| Advisory API | Proposal evaluation, schedule intake, audits, fallback job endpoints | `apps/advisory_api` |
| Final Twin Support API | Scenario catalog, topology, PF chart payloads, map support | `apps/final_twin_support` |
| EV-side Bridge | Recommendation contract and action mapping | `apps/evside_bridge` |
| OPF Worker | Async OPF/AC-PF fallback execution | `apps/opf_worker` |
| Advisory Core | Domain models, gates, policy, persistence, model registry | `packages/grid_advisory` |
| Surrogate Runtime | Tensor builders and checkpoint adapters | `packages/surrogate_runtime` |
| Data Pipelines | Ingestion, scenario generation, model training/evaluation, packaging | `pipelines` |

## Bounded Contexts

| Context | Owns | Does Not Own |
|---|---|---|
| Dashboard | presentation, selection, charts, operator workflow | scientific truth or model decisions |
| Advisory Runtime | proposal evaluation, gates, verdicts, audits | raw data generation |
| Digital Twin Support | scenario catalog, topology/PF payload lookup | advisory approval |
| Surrogate Runtime | model loading, tensor creation, prediction | policy verdict by itself |
| Fallback Worker | exact OPF/AC-PF job execution and validation | automatic UI approval |
| EV-side Bridge | station recommendation and action mapping | PF/OPF/voltage prediction |
| Data Pipelines | dataset generation, cleaning, packaging | live serving |
| Artifact Registry | hashes, manifests, model/data references | hidden local paths |

## Data Flow

1. The dashboard selects an area, station, scenario, and optional 48-step EV schedule.
2. The advisory API validates the proposal or EV-company schedule contract.
3. The surrogate runtime builds model-compatible tensors and returns predictions if the promoted checkpoint and support artifacts are valid.
4. The policy core evaluates UQ, OOD/support, physics, model promotion, fixture, and fallback status.
5. The fallback chain may use exact cached OPF/AC-PF evidence or queue a worker job when explicitly enabled.
6. The API persists an audit record and returns the verdict, gates, provenance, timings, and truth labels.
7. The dashboard renders the response without presenting provisional, fixture, cached, or scenario-summary evidence as operational approval.

## Failure Modes

| Failure | Required System Behavior |
|---|---|
| Missing model artifact | fail closed with explicit unavailable/model reason |
| Corrupt manifest or hash mismatch | fail closed; do not load checkpoint |
| OOD or high uncertainty | block independent `OK`; escalate to exact evidence or fallback if configured |
| Missing PF chart payload | show unavailable UI state; do not fabricate chart values |
| OPF worker unavailable | show cached evidence only or safe blocker |
| Redis/Postgres unavailable | return actionable service health error; avoid silent approval |
| EV-side mapping unavailable | show recommendation unavailable or replay/portable mode; do not invent station action mapping |

## Scaling Strategy

The source code remains modular-monolith first. If the project later needs independent scaling, extract at process boundaries already visible in Docker:

- dashboard static hosting;
- advisory API;
- final-twin support API;
- EV-side bridge;
- OPF fallback worker pool.

No extraction should happen before contracts, tests, and artifact manifests are stable.
