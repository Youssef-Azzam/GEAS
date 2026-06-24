# ADR-006: Treat Docker Containers as Deployment Units, Not Source Boundaries

## Status

Accepted

## Context

The current runtime uses multiple containers: dashboard, advisory API, final-twin support API, EV-side API, OPF worker, Redis, and Postgres. These containers exist because the processes have different runtime needs, memory profiles, and dependency stacks.

That does not mean the source code should be split into multiple independent repositories or microservices.

## Decision

Use Docker containers as deployment units only. Source ownership remains modular-monolith:

- app entrypoints live in `apps/`;
- shared logic lives in `packages/`;
- offline pipelines live in `pipelines/`;
- Dockerfiles and Compose files reference those modules.

## Consequences

### Positive

- Runtime can stay practical without creating source fragmentation.
- Low-RAM deployments can stop heavy workers by default.
- Future service extraction remains possible without redesigning the domain.

### Negative

- Dockerfiles must be updated after source migration.
- Import paths must be tested carefully during reorganization.

### Neutral

- Existing containers remain a valid deployment model.

## Alternatives Considered

- One container for everything: rejected because dashboard, API, worker, Redis, and Postgres have different lifecycle needs.
- One repo per container: rejected because it would duplicate contracts and increase maintenance cost.

## References

- [System Architecture](../architecture/SYSTEM_ARCHITECTURE.md)
