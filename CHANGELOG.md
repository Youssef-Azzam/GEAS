# Changelog

This project follows semantic versioning for public source releases. Historical prototype commits predate this changelog and retain their original Git metadata.

## [0.1.0-alpha.1] - 2026-09-23

### Added

- Modular-monolith architecture and architecture decision records.
- Advisory API, EV-company schedule intake, EV-side recommendation bridge and optional fallback job contracts.
- Fail-closed uncertainty, support/OOD, physics and promotion gates.
- React dashboard with advisory workflow, topology, schedule and audit views.
- PF/OPF data, training and evaluation pipelines with target-leakage safeguards.
- Small pinned advisory registry and a rejected exact-fallback test fixture.
- Source-only and artifact-integration test modes.
- Docker Compose deployment definitions and public release verification.

### Security

- Removed credentials and machine-specific runtime paths from the publication boundary.
- Rewrote reachable history to remove the legacy token-bearing notebook.
- Added automated checks for credentials, personal paths and oversized files.

### Known limitations

- The complete dashboard, topology and EV-side runtime bundles are not yet published.
- The PF checkpoint is provisional; the OPF checkpoint is a repair research candidate.
- Exact OPF/AC-PF fallback remains optional and must pass all physical validation gates.
- This release is a research prototype, not utility operational approval.
