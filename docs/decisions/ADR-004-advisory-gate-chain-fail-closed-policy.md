# ADR-004: Keep the Advisory Gate Chain Fail-Closed

## Status

Accepted

## Context

The advisory runtime combines provisional PF surrogate inference, UQ/OOD checks, model promotion status, physics gates, cached OPF evidence, optional exact fallback, and fixture/demo paths.

The main safety risk is presenting a weak model prediction, missing data, scenario-summary evidence, or fixture as operational approval.

## Decision

Use a chain-of-responsibility advisory gate:

1. validate the proposal;
2. resolve station, scenario, and snapshot context;
3. validate model artifact, manifest, promotion state, hashes, calibration, and OOD support;
4. run surrogate inference only if eligible;
5. evaluate UQ/OOD/support gates;
6. evaluate physics gates;
7. use exact cached evidence or exact fallback if required and available;
8. return a safe verdict with reason codes and provenance.

The system fails closed. Missing evidence, failed gates, corrupt artifacts, unsupported scenarios, and unavailable fallback routes cannot silently return approval.

## Consequences

### Positive

- Safety behavior is explainable and auditable.
- UI truth labels stay consistent with backend evidence.
- Provisional and exact evidence remain visibly different.

### Negative

- Some demo cases will return caution or rejection even when a user expects an optimistic answer.
- More metadata must be carried in responses.

### Neutral

- Exact fallback may return approval only when exact proposal-hash validation and physical checks pass.

## Alternatives Considered

- Surrogate-first approval: rejected because provisional models and missing support evidence are not sufficient.
- UI-only warnings: rejected because safety must be enforced by backend policy, not only presentation.

## References

- [System Architecture](../architecture/SYSTEM_ARCHITECTURE.md)
- [Software Engineering Baseline](../architecture/SWE_BASELINE.md)
