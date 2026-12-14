# Grid-EV Advisory System Documentation

This directory is the public documentation root for the GitHub-ready source package.

The current engineering workspace contains many historical reports, generated artifacts, and local deployment evidence. The GitHub version should expose only the curated documentation needed to understand, run, verify, and extend the system.

## Documentation Map

- [System Architecture](architecture/SYSTEM_ARCHITECTURE.md) defines the modular-monolith architecture.
- [Public Module Map](architecture/PUBLIC_MODULE_MAP.md) maps current implementation files to the target GitHub layout.
- [Design Patterns](architecture/DESIGN_PATTERNS.md) records the main software design patterns used by the system.
- [Software Engineering Baseline](architecture/SWE_BASELINE.md) defines source, data, path, testing, and truth-label rules.
- [Architecture Decisions](decisions/README.md) indexes the accepted and proposed ADRs.
- [GitHub Publication Walkthrough](development/GITHUB_SERIAL_PUBLICATION_WALKTHROUGH.md) gives the reviewed branch, tag and push sequence.
- [Remote Artifacts](data/REMOTE_ARTIFACTS.md) distinguishes bundled, published and unavailable data/model groups.

## Publication Rule

Only documentation that is useful for a public technical reader belongs here. Internal handoff notes, chat-derived reports, private deployment credentials, generated data, model checkpoints, and raw evidence dumps must remain outside the GitHub source package.
