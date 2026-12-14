# ADR-002: Keep Data and Model Artifacts Outside Git

## Status

Accepted

## Context

The project contains large generated datasets, raw data, solver outputs, dashboard payloads, model checkpoints, and archive shards. These artifacts are necessary for reproducibility but are not appropriate for normal Git history.

GitHub warns on files above 50 MiB and blocks files above 100 MiB in regular Git repositories. The repository should remain source-first and restore artifacts from external storage.

## Decision

Keep large data and model artifacts outside GitHub. GitHub stores:

- source code;
- tests;
- Docker and deployment config;
- public documentation;
- artifact manifests;
- restore scripts;
- small examples only.

Artifacts are restored from Hugging Face, Google Drive, or another declared storage location using checksummed manifests.

## Consequences

### Positive

- Git clone remains fast and maintainable.
- Large artifacts can be versioned independently.
- Reproducibility is preserved through hashes and manifests.
- Secret and licensing risk is reduced.

### Negative

- A fresh clone requires an artifact restore step.
- Offline development needs a previously restored artifact cache.
- Artifact links must be maintained.

### Neutral

- Some generated data may be public, private, or source-pointer-only depending on licensing.

## Alternatives Considered

- Commit all data to Git: rejected because it would make the repo too large and fragile.
- Use Git LFS for everything: rejected as the primary strategy because this project has many large research artifacts better handled by dataset/model storage.
- Keep only local backups: rejected because collaborators and future recovery need reproducible remote references.

## References

- [Software Engineering Baseline](../architecture/SWE_BASELINE.md)
