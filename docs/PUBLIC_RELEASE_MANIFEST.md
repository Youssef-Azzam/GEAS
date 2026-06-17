# GEAS+ public source release map

This document describes the contents of the GitHub source archive prepared from the current publication candidate. It is a source release, not a complete data mirror. Large datasets, checkpoints, solver outputs and raw GIS inputs remain external and are referenced by versioned manifests.

## Included in the source archive

| Archive path | Contents |
|---|---|
| `apps/` | Thin deployable API, support, EV-side and dashboard adapters; byte-identical compatibility copies are excluded |
| `packages/` | Shared contracts and modular-monolith package boundaries; duplicate executable copies are excluded |
| `src/` | EV-side bridge, ingestion and project support code |
| `implementation_root/` | Current research/runtime implementation retained for compatibility; consolidation remains future work |
| `pipelines/` | Data-ingestion, scenario, training/evaluation and packaging entrypoints |
| `scripts/` | Safe runtime and development utilities; browser-profile and secret-inspection helpers are excluded |
| `tests/` | Backend and frontend contract tests |
| `dashboard/` | React/Vite source and package metadata without generated payloads or `node_modules` |
| `docker/` and Compose files | Local deployment definitions and container entrypoints, excluding local-data overrides |
| `config/`, `configs/`, `schema/`, `specs/` | Configuration, schema and project specification files |
| `docs/` | Technical architecture, API, data-access and operation documentation |
| `README.md` | Public overview, operation path, methods and current research scope |
| `DATA_ACCESS.md` | External artifact restore and provenance instructions |
| `docs/HUGGINGFACE_DATASET_CARD.md` | Public dataset-card draft |
| `docs/DEVELOPMENT_HISTORY.md` | Recorded history and import/provenance boundaries |
| `data/remote_artifacts.manifest.json` | Bundled, remotely published and explicitly unavailable artifact states |
| `outputs/advisory/model_registry/` | Selected small provisional PF and repair-candidate OPF registry with SHA-256 metadata |
| `outputs/advisory/fallback_jobs/fallback-e5768df3dc2247c5/` | Rejected exact-fallback fixture used to test fail-closed evidence handling |

## Excluded from the source archive

- Raw `data/`, `outputs/`, `deploy/runtime/` and generated dashboard payloads, except their safe README/manifest files.
- Model checkpoints, Parquet/SQLite/NumPy/PyTorch files, archives and solver run outputs, except the two explicitly allow-listed evidence groups above.
- `.git/`, virtual environments, dependency caches, `node_modules`, build products and logs.
- Notebook files and notebook-builder helpers containing captured outputs or old workstation paths.
- `.env.local.generated`, local-data Compose overrides and machine-specific mounts.
- Browser automation/profile helpers, secret-inspection utilities, browser state, cookies, history and private reports.
- The review evidence directory and the mixed archive containing browser profile paths.

The exclusions are deliberate. A public GitHub archive must not contain credentials or session state, and GitHub is not the storage layer for multi-gigabyte scientific artifacts.

## External restore mapping

| Logical group | Restore location | Source of truth |
|---|---|---|
| Curated dashboard payloads | `deploy/runtime/` and `dashboard/public/data/` | A pinned runtime release or approved Drive/Hugging Face artifact |
| PF/OPF model registry | `outputs/advisory/model_registry/` | A pinned model release with hashes and feature schema |
| Scenario and EV mappings | `data/project_intelligence/` | Versioned mapping bundle |
| Training snapshot inputs | `data/digital_twin_outputs/` | Dataset release and manifest |
| EV-side actor/replay inputs | Configured EV-side paths | Pinned checkpoint, preprocessing and action catalog |
| Optional solver inputs | Fallback manifest paths | Licensed network/scenario bundle and solver environment |

Do not infer a restore path from a local PC path. Every external artifact must state its revision, SHA-256, size, archive root, destination, license and status.

## Current scope statement

This release represents the implementation completed so far: a research/demo advisory platform with data pipelines, surrogate-runtime code, fail-closed advisory gates, dashboard workflows, EV-side recommendation integration and optional fallback interfaces. Source-only CI is included. Future work includes completing the external runtime artifact publication, finishing canonical module consolidation, connecting trained OPF inference to the UI, and running the restored-artifact suite in a reproducible hosted environment.

The archive must not present heuristic previews as trained-checkpoint inference, solver completion as physical feasibility, or a dashboard as utility approval. These boundaries protect the reproducibility and interpretation of the work while allowing future improvements to be published normally.
