# ADR-001: Use a Modular Monolith Source Architecture

## Status

Accepted

## Context

Grid-EV Advisory System Plus combines a dashboard, advisory API, digital-twin support API, EV-side bridge, surrogate model runtime, OPF/AC-PF fallback worker, and data/model artifact pipelines.

The project needs clear boundaries for academic review and GitHub publication, but it is not large enough to justify independent microservice repositories. Heavy datasets and solver artifacts also make reproducibility more important than service fragmentation.

## Decision

Use one GitHub repository organized as a modular monolith:

- `apps/` for process entrypoints;
- `packages/` for shared domain, policy, model, persistence, and runtime modules;
- `pipelines/` for offline data/model/artifact generation;
- `docs/` for public technical documentation.

Docker may still run separate containers for different processes, but the source design remains one coherent system.

## Consequences

### Positive

- Easier to review, test, and publish.
- Shared contracts reduce duplicated schema logic.
- Lower operational complexity than microservices.
- Future service extraction remains possible at Docker/process boundaries.

### Negative

- Independent scaling is limited until a module is extracted.
- Requires discipline to prevent module-boundary erosion.
- Initial reorganization requires compatibility wrappers or careful import migration.

### Neutral

- The existing deployed containers remain valid; this ADR changes source organization, not necessarily runtime topology.

## Alternatives Considered

- Keep current mixed workspace layout: rejected because it mixes source, reports, generated artifacts, and local runtime state.
- Full microservices: rejected because it adds network contracts, deployment complexity, and operational cost before the project needs them.
- Single flat monolith: rejected because it hides safety and artifact boundaries.

## References

- [System Architecture](../architecture/SYSTEM_ARCHITECTURE.md)
- [Public Module Map](../architecture/PUBLIC_MODULE_MAP.md)
