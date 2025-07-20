# Contributing

Contributions should preserve the separation between domain policy, model inference, presentation and external artifacts.

## Development checks

1. Use Python 3.12 and Node 22.
2. Install Python development dependencies with `python -m pip install -e ".[dev]"`.
3. Run `python -m pytest -q -p no:cacheprovider`.
4. In `dashboard/`, run `npm ci`, `npm audit --audit-level=high`, `npm run lint`, `npm test`, and `npm run build` with `DASHBOARD_SKIP_PHASE_EXPORT=1`.
5. Run `python scripts/verification/verify_public_release.py` before committing.

Artifact-integration tests require a separately restored and verified data bundle. Set `GEAS_RUN_ARTIFACT_TESTS=1` only after following `DATA_ACCESS.md`.

## Change rules

- Never commit credentials, browser state, local absolute paths or private deployment configuration.
- Keep large datasets, generated outputs and full model runs outside Git.
- Add or update tests when behavior changes.
- Label model predictions, heuristic previews, cached evidence and exact solver results separately.
- Do not make operational-approval claims from a surrogate result, solver completion or dashboard screenshot.
- Record architecture changes in an ADR under `docs/decisions/`.

Use focused commit messages such as `fix: reject incomplete temporal predictions` or `docs: clarify artifact restore boundary`.
