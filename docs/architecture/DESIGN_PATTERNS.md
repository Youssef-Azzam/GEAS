# Design Patterns

This file records the design patterns that should be visible in the public source. The purpose is to make the system easier to review and harder to misrepresent.

| Pattern | Where Used | Reason |
|---|---|---|
| Ports and Adapters | API entrypoints, model loaders, OPF solver calls, EV-side bridge | keeps domain logic independent from FastAPI, React, Docker, files, and external tools |
| Strategy | PF model adapter, OPF candidate adapter, EV-side live/replay/portable modes | allows runtime behavior to be swapped without changing policy logic |
| Chain of Responsibility | surrogate prediction -> UQ/OOD gate -> physics gate -> fallback -> safe policy | matches the advisory safety workflow |
| Registry | model manifests, overlay manifests, remote artifacts | avoids hardcoded paths and supports immutable evidence |
| Repository | audit records, fallback jobs, evaluations | isolates persistence from policy code |
| Factory | request builders, tensor builders, model candidate configs | makes construction deterministic and testable |
| Adapter | OPF worker output, EV-side output, dashboard payloads | normalizes external formats into stable internal contracts |
| Null Object | missing PF payload, missing session ledger, fixture/unavailable states | prevents crashes and prevents fake data |
| Command / Job | PF simulation and OPF fallback jobs | handles long-running work explicitly |
| DTO / Schema Contracts | Pydantic schemas and frontend API clients | keeps backend/frontend wire formats explicit |

## Pattern Boundaries

### Ports and Adapters

The domain layer defines interfaces for model loading, artifact lookup, fallback execution, persistence, and recommendation. FastAPI routes, Docker containers, local files, Hugging Face downloads, and dashboard clients are adapters.

Rule: domain modules must not import FastAPI, React, notebook code, Docker-specific code, or local filesystem constants.

### Chain of Responsibility

The advisory decision path must remain ordered and auditable:

1. validate proposal;
2. resolve station/scenario/snapshot context;
3. evaluate model availability and promotion state;
4. run surrogate prediction if eligible;
5. evaluate UQ/OOD/support gates;
6. evaluate physics gate;
7. use exact evidence or fallback when required and available;
8. produce a safe verdict with reason codes.

Rule: a provisional surrogate can return caution or rejection, but it must not independently return operational `OK`.

### Registry

Data and model artifacts must be referenced by manifest records, not by hidden local paths.

Required manifest properties:

- artifact id;
- artifact role;
- source URI;
- local restore path;
- hash;
- size;
- license/provenance status;
- limitations;
- required runtime capability.

### Null Object

When evidence is missing, the system should return a typed unavailable object rather than `null` where the UI expects a structured result.

Examples:

- unavailable PF chart payload;
- unavailable station session ledger;
- unavailable EV-side action mapping;
- unavailable OPF overlay.

The unavailable object must include a reason and must not contain fabricated numeric values.
