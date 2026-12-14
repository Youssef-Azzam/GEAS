# Architecture Documentation

This folder contains the GitHub-ready architecture baseline for Grid-EV Advisory System Plus.

## Files

- [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md): high-level architecture, bounded contexts, runtime components, and failure modes.
- [DESIGN_PATTERNS.md](DESIGN_PATTERNS.md): design patterns used across the runtime, dashboard, data, and model layers.
- [PUBLIC_MODULE_MAP.md](PUBLIC_MODULE_MAP.md): current-to-target module mapping for the repository reorganization.
- [SWE_BASELINE.md](SWE_BASELINE.md): basic software engineering rules that every public module must follow.

## Architecture Position

The source repository is a modular monolith. Docker containers are process boundaries for deployment, not independent source-code ownership boundaries.
