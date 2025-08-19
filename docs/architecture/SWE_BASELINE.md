# Software Engineering Baseline

This baseline defines the minimum engineering quality required before the project is uploaded to GitHub.

## Source Rules

- Runtime source must be deterministic, importable, and testable without notebooks.
- Domain logic must not import FastAPI, React, Docker, notebook files, or local-machine paths.
- Public comments should explain engineering intent or domain constraints. Remove internal agent notes, chat instructions, temporary commentary, and personal deployment notes.
- Code should use explicit contracts instead of ad hoc dictionaries where the value crosses module or process boundaries.
- Use compatibility wrappers during migration only when they are documented and scheduled for removal.

## Data Rules

- Large data, checkpoints, generated payloads, solver outputs, and local caches stay outside GitHub.
- GitHub stores manifests, restore scripts, data cards, and small examples only.
- Every external artifact must have a source URI, size, hash, restore path, purpose, and license/provenance state.
- The system must not fabricate missing PF, OPF, session, recommendation, or topology data.

## Path and Configuration Rules

- No source code may require a workstation-specific drive, user-profile, or deployment-machine absolute path.
- Runtime paths must come from environment variables or a config object.
- Required environment variables must be documented in `.env.example`.

Recommended variables:

```text
GRID_EV_DATA_ROOT=
GRID_EV_MODEL_REGISTRY=
GRID_EV_DASHBOARD_DATA_ROOT=
GRID_EV_RUNTIME_MODE=
GRID_EV_DATABASE_URL=
GRID_EV_REDIS_URL=
```

## Testing Rules

- Python contracts and runtime modules must compile.
- Pydantic schema variants must be tested.
- Advisory gates must be tested for approved, provisional, rejected, fixture, missing artifact, OOD, UQ failure, and fallback cases.
- Dashboard API clients and major panels must have frontend tests for success, unavailable, and error states.
- Docker smoke tests should run without starting the OPF worker by default on low-RAM machines.

## Public Truth Labels

The UI, API, docs, and model cards must preserve these distinctions:

- `model_prediction`: surrogate prediction, not exact physics.
- `provisional_model`: gated research/runtime candidate, not final approval.
- `repair_candidate`: OPF surrogate preview, not exact OPF/AC-PF.
- `cached_evidence`: previously generated evidence, not a fresh solver run.
- `exact_fallback`: exact proposal-hash solver evidence with validation.
- `fixture`: demo data.
- `unavailable`: missing or unsupported data.

## GitHub Preflight Gate

Before initializing or pushing the public repository, run a preflight that fails on:

- files larger than 50 MiB;
- credentials, tokens, `.env` files, SSH material, or cloud access material;
- hardcoded personal paths in source;
- generated data or checkpoints staged for Git;
- notebook outputs containing private paths or large embedded state;
- imports that break after the modular-monolith move.
