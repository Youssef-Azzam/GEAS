# ADR-003: Use Ports and Adapters for Runtime Boundaries

## Status

Accepted

## Context

The system integrates FastAPI routes, React UI clients, model checkpoints, Parquet/JSON payloads, Redis/RQ jobs, Postgres/SQLite persistence, EV-side recommendation artifacts, and OPF/AC-PF solver workflows.

If domain policy imports these details directly, the code becomes hard to test and difficult to publish cleanly.

## Decision

Use ports and adapters:

- domain and policy code defines stable interfaces;
- FastAPI, file storage, Redis, Postgres, model loaders, and EV-side/OPF integrations implement adapters;
- contracts are represented as explicit DTO/schema objects.

## Consequences

### Positive

- Domain policy can be tested without Docker or external files.
- Adapters can change without rewriting core safety logic.
- Missing or unavailable evidence can be represented cleanly.

### Negative

- More interface code is required.
- Migration from the current mixed implementation requires careful import cleanup.

### Neutral

- Some adapter modules may remain thin wrappers around existing implementation during the transition.

## Alternatives Considered

- Direct imports everywhere: rejected because it couples policy to infrastructure.
- Full plugin architecture: rejected because it is unnecessary for the current project scale.

## References

- [Design Patterns](../architecture/DESIGN_PATTERNS.md)
