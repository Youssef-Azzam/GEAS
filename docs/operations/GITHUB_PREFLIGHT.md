# GitHub Preflight

Before pushing this repository:

1. Run `python scripts/verification/verify_public_release.py` to check candidate files, credentials, personal paths, size limits and artifact states.
2. Confirm `python -m compileall` and Ruff pass for the published Python folders.
3. Confirm the source-only Pytest suite passes; record artifact-dependent tests as skipped unless their data is restored.
4. Confirm dashboard audit, lint, tests and production build pass with `DASHBOARD_SKIP_PHASE_EXPORT=1`.
5. Confirm `docker compose -f docker-compose.advisory.yml config --quiet` succeeds.
6. Run `git diff --check` and inspect `git status --short` before every commit.
7. Confirm every `published` artifact has a URI and pinned revision, every `bundled` artifact has integrity metadata, and every unavailable artifact is explicitly `not_published`.
8. Confirm the release tag points to the reviewed commit and the source archive hash matches the delivered file.

The local wrapper `scripts/verification/run_public_release_checks.ps1` performs the source-only checks. It does not claim that external data or a public deployment was validated.
