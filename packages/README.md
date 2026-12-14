# Shared Packages

This folder documents the intended reusable-package boundary. The current
release keeps canonical code in its established import locations to avoid a
risky package-name migration immediately before publication.

Target packages:

- `grid_advisory`: contracts, domain models, advisory policy, fallback contracts, persistence, and artifact access.
- `surrogate_runtime`: PF/OPF surrogate checkpoint adapters and training-compatible tensor builders.

No duplicate executable implementation is published here. A future package
migration must preserve the public contracts and tests before moving imports.
