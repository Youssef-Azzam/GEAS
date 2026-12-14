# ADR-005: Use Noncommercial Source-Available Licensing

## Status

Proposed

## Context

The project is intended for academic, research, and demonstration use. The owner wants to publish the code while preventing unrestricted commercial reuse.

Noncommercial licenses are source-available but are not OSI open-source licenses. This distinction must be clear in the public README and license files.

## Decision

Use the following publication default, pending final owner/legal confirmation:

- code: PolyForm Noncommercial 1.0.0;
- documentation and selected figures: Creative Commons Attribution-NonCommercial 4.0;
- data and model artifacts: separate data/model license notices based on source provenance.

## Consequences

### Positive

- Allows public review and educational reuse.
- Makes commercial reuse restrictions explicit.
- Keeps third-party data/model licensing separate from code licensing.

### Negative

- The project cannot be described as OSI open source.
- Some journals, institutions, or collaborators may prefer a permissive license.
- Legal review is still required before final publication.

### Neutral

- A future dual-license model can be added if commercial users request permission.

## Alternatives Considered

- MIT or Apache-2.0: rejected as the default because they allow commercial reuse.
- AGPL/GPL: rejected as the default because they still allow commercial use under copyleft terms.
- All rights reserved: rejected because it blocks useful academic collaboration.

## References

- [Software Engineering Baseline](../architecture/SWE_BASELINE.md)
