# Restore From Archive

## Local machine with an existing artifact archive

Restore or mount each artifact at the project-relative location declared in `data/remote_artifacts.manifest.json`. Keep any machine-specific mount override in `docker-compose.local-data.yml`; that file is ignored by Git.

## Fresh clone

1. Inspect `data/remote_artifacts.manifest.json`.
2. Keep `bundled` records in place; they are part of the source release.
3. Download `published` records from their pinned URI/revision and verify integrity.
4. Do not attempt to download `not_published` records. Obtain an approved archive or regenerate them from licensed inputs.
5. Extract or copy each artifact into its declared `local_restore_path`.
6. Run `.\scripts\dev\initialize_local_env.ps1` to create an ignored local `.env`.
7. Validate with `docker compose -f docker-compose.advisory.yml config --quiet` before starting services.

The OPF fallback worker is intentionally not part of the default low-RAM startup command.

## Phase 2 profile restore

See the [Phase 2 restore guide](docs/data/PHASE2_RESTORE.md) for versioned profiles and their availability.
