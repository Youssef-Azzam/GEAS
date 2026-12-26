# Grid-EV Advisory System Plus (GEAS+)

Developed by [Youssef Abdelfatah Abdelazeem Azzam](https://github.com/Youssef-Azzam) and [Raya Fouad Mohamed El Said](https://github.com/AnsR10S).

Grid-aware evaluation of electric-vehicle charging schedules using representative distribution-network models, power-flow surrogates, uncertainty checks, and optional solver validation.

GEAS+ connects a proposed charging schedule to its station, point of connection, feeder context, and scenario. It estimates voltage and thermal effects, applies advisory rules, and presents the result through an interactive map and time-series dashboard. The EV-side bridge contributes station recommendations; the grid-side service evaluates the proposed load.

**Status:** Research alpha. The source-only test suite and dashboard build run without private datasets. Full map, EV-side and solver demonstrations require the artifact groups declared in `data/remote_artifacts.manifest.json`. Surrogate predictions and repair previews do not constitute utility operational approval.

## Quickstart (Windows / macOS / Linux / Docker)

Use a full Git clone, Python 3.10–3.13 with pip and venv, and Docker Compose v2 for service launch. Double-click `setup.bat` or run `./setup.sh` for a menu. Run commands from the repository root.

[SEGAN reproduction files](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility) are public with automatic gating. Sign in and select **Agree and access repository** (Name + Email, instant approval). Revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53` contains 11 locked files (233,165,281 bytes). [Application releases](https://huggingface.co/datasets/AIsekai/GEAS_Releases) are separately gated and publicly listed; wait for approval if prompted. Use `hf auth login` or set `HF_TOKEN` in the process environment with read access. Never commit tokens.

| Profile · download | Windows | macOS / Linux | Restore + Docker launch |
|---|---|---|---|
| demo · 3.3 MiB | `setup.bat demo` | `./setup.sh demo` | `setup.bat docker-demo` or `./setup.sh docker-demo` |
| runtime · 313 MiB | `setup.bat runtime` | `./setup.sh runtime` | `setup.bat docker-runtime` or `./setup.sh docker-runtime` |
| solver-addon · 1.2 MiB | `setup.bat solver` | `./setup.sh solver` | Input files only; no worker startup |
| segan · 233 MB | `setup.bat segan` | `./setup.sh segan` | Research files only |

Each restore uses a local `.venv` and verifies file hashes. Choose demo **or** runtime per checkout. For offline verification use `setup.bat verify segan` or `./setup.sh verify segan` (default: demo). Docker modes start the [dashboard](http://localhost:4174), [advisory](http://localhost:8088/health), [support](http://localhost:5178/health) and [EV bridge](http://localhost:8090/health). See [restore details](docs/data/PHASE2_RESTORE.md).

## Capabilities

- Geographic exploration of secondary areas, representative topology, stations and available scenarios.
- Intake of a station charging schedule with 48 half-hour steps.
- PF surrogate inference adapters with feature-schema and model-manifest checks.
- Uncertainty, training-support, predicted-physics and model-promotion gates.
- Advisory responses containing a verdict, reason codes, provenance, audit identifier and timing metadata.
- EV-side recommendation modes for live checkpoint inference, replay evidence and portable/unavailable operation.
- Optional queued OPF/AC-PF fallback and exact cached-evidence matching.
- Offline data ingestion, representative feeder construction, scenario generation, PF/OPF labeling, training and evaluation.

The dashboard's current conservative and repair-oriented schedule curves are deterministic heuristic previews. They are **not inference from the two OPF checkpoints named in the UI**. OPF surrogate training code and model artifacts are separate capabilities; trained-model comparison requires a verified inference integration.

## Architecture

GEAS+ uses one source repository with separate runtime processes. The intended modular-monolith design shares contracts and domain policy internally; Docker separates workloads with different memory and execution requirements.

```mermaid
flowchart LR
    UI[Dashboard] --> API[Advisory API]
    UI --> Support[Topology and scenario support]
    UI --> EV[EV-side recommendation bridge]
    API --> Features[Feature builder and model registry]
    Features --> PF[PF surrogate adapter]
    PF --> Gates[UQ, support, physics and promotion gates]
    Gates --> Decision[Advisory policy]
    Decision --> Audit[(Audit and job records)]
    Decision --> Queue[Optional Redis queue]
    Queue --> Worker[OPF and AC-PF worker]
    Worker --> Audit
    Support --> Data[(Restored data and dashboard payloads)]
    Features --> Models[(Pinned model artifacts)]
```

These processes are not independent source ownership boundaries. The grid-advisory policy should not depend on presentation code, and model inference should not independently assign operational approval.

### Current source locations

| Location | Responsibility |
|---|---|
| `dashboard/` | React/Vite dashboard and API clients used by the Docker build |
| `implementation_root/advisory_service/` | Contracts, feature construction, registry, gates, policy, persistence and jobs |
| `implementation_root/surrogate/pf_opf_v2/` | PF features, baseline/model definitions, temporal training and evaluation |
| `implementation_root/surrogate/opf_ac_ev/` | OPF dataset preparation, training and evaluation |
| `implementation_root/solver/` | PF/OPF labeling and solver integration |
| `implementation_root/scenario_factory/` | Scenario construction and campaign configuration |
| `src/` | Ingestion, canonicalization, grid construction, legacy phases and EV-side bridge |
| `scripts/` | Runtime entrypoints and offline pipeline commands |
| `tests/` | Backend contracts, policy, pipeline and integration tests |
| `docker/` | Runtime images and dependency definitions |
| `apps/`, `packages/`, `pipelines/` | Migration destinations; some copied implementations are not yet canonical |

Do not edit a copied module under `apps/` or `packages/` and assume the deployed entrypoint uses it. Follow the import from the runtime command until migration is complete.

## Methods

### Data and representative grid construction

The pipeline ingests UK Power Networks network context and demand aggregates, Optimise Prime charging/load evidence, SimBench profiles and network references, Dundee charging sessions, and spatial inputs such as roads, boundaries and UPRN locations. Availability and usage vary by pipeline and snapshot; the presence of an input in a data lake is not proof that every experiment used it.

Canonicalization normalizes identifiers, timestamps, units and source schemas. Spatial and identifier crosswalks connect depots/stations with network anchors. Representative feeder construction uses demand clustering, capacity/load heuristics and road-constrained routing. Generated connections carry provenance and must not be described as an observed utility cable inventory.

Scenario generation produces time-dependent base demand and EV injections. Pandapower-based AC power-flow runs supply physical labels. OPF labeling uses optimization and post-control validation; solver convergence, constraint satisfaction and advisory acceptance remain separate results.

### PF surrogate models

The main predictive task is regression over electrical quantities such as bus voltage and line/transformer loading. The temporal implementation includes persistence and time-index means, ridge and histogram gradient-boosting baselines, MLP/RNN/temporal-CNN models, graph-recurrent and diffusion variants, and edge-aware temporal PF networks. Some graph variants are project-specific or style-based implementations, not claims of exact reproduction of another paper.

Features combine graph connectivity, electrical attributes and time-varying injections. Runtime inputs are checked against a feature schema and must exclude solved target columns. Model registry entries record artifact identity, calibration, training support and promotion status.

### OPF surrogate research

The OPF pipeline predicts optimized charging quantities and related outcomes. Comparators include leaving the original schedule unchanged, time/family means, linear regression, tree ensembles, conservative delta estimates and neural/graph models. Changed-schedule subsets are evaluated separately because an apparently small global error can hide failure to learn useful repairs.

The publication pipeline keeps pre-solver inputs separate from solved targets and rejects target leakage in the OPF feature contract. A trained model, a browser heuristic and an exact solver result remain separate evidence classes in figures and API responses.

### EV-side reinforcement learning

The bridge includes a MaskablePPO actor adapter and action-to-station mapping. It ranks available candidate stations and attaches grid-risk information. It can instead return replay or portable evidence when the required checkpoint or mappings are unavailable. This recommendation interface does not itself solve PF/OPF or establish that a complete closed-loop training campaign has been validated.

## Evaluation

For a representative grid experiment, see the [system architecture](docs/architecture/SYSTEM_ARCHITECTURE.md) and restore the applicable inputs from [DATA_ACCESS.md](DATA_ACCESS.md). The road-constrained topology entry point, `python phase3_7_build_road_constrained_cables.py --help`, accepts an OS Open Roads GeoPackage and a Phase 3.6 snapshot. Its output complements the Phase 4 scenario and power-flow pipeline.

Regression error and safety classification answer different questions. Use voltage/loading error metrics to assess numerical prediction. Derive safe/near/violation labels using documented engineering thresholds and a stated aggregation rule, then report violation recall, false-safe rate and confusion matrices. Do not describe MAE as a classification accuracy percentage.

For OPF candidates, report schedule/energy error, improvement against no-op, changed-row performance, served/unserved energy and independently validated constraint outcomes. For uncertainty, report calibration coverage and interval width on held-out data. Runtime comparisons should identify cold/warm execution, hardware, data size, and whether results were cached.

This README does not assign a universal accuracy or speedup number. Published metrics should link to a pinned checkpoint, dataset manifest, split definition and reproducible evaluation report.

## Data and model artifacts

Large data and training runs are external to Git. [DATA_ACCESS.md](DATA_ACCESS.md) describes the verified existing collection, archive layout and external artifact groups. Use the [Phase 2 restore guide](docs/data/PHASE2_RESTORE.md) to restore the pinned gated Demo, Runtime or optional Solver Add-on. Git tracks the selected advisory registry and one rejected exact-fallback fixture used by source tests.

The known public collection is [AIsekai/lv-twin-checkpoints](https://huggingface.co/datasets/AIsekai/lv-twin-checkpoints). Its reviewed revision is `07bd46d2b3caae056e04b012ef6801debcae8c10`. It contains distributed scenario/solver artifacts and is not, by itself, a complete application restore package.

The application expects selected content under `data/`, `outputs/advisory/model_registry/`, `deploy/runtime/`, and `dashboard/public/data/`. Restore manifests must specify exact destinations and hashes. Browser profiles, session cookies, private logs and credentials are never public dataset inputs.

## Running the project

Use Docker Compose for the runtime and a separate environment for data/model development. The images use Python 3.12 and Node 22. Compose configuration and source builds are verified, and the full map and EV-side workflows use the applicable restored artifacts.

After restoring the runtime artifacts and completing the release fixes, the existing Compose entrypoints are:

```powershell
.\scripts\dev\initialize_local_env.ps1
docker compose -f docker-compose.advisory.yml config --quiet
docker compose -f docker-compose.advisory.yml up -d --build postgres redis advisory-api final-twin-support evside-api dashboard
docker compose -f docker-compose.advisory.yml ps
```

Open `http://localhost:4174`. The advisory API runs at `http://localhost:8088`, support at `http://localhost:5178`, and the EV-side bridge at `http://localhost:8090` under the default local port configuration.

The fallback worker is omitted from this command. A queued fallback is not a completed result. Start the worker only when its inputs, memory budget and solver dependencies are available:

```powershell
docker compose -f docker-compose.advisory.yml up -d --build opf-fallback-worker
```

Stop the stack without deleting database volumes:

```powershell
docker compose -f docker-compose.advisory.yml down
```

Local Compose credentials and published ports are development settings. Use the environment-driven deployment configuration and reviewed access controls for a public service.

### API contracts

| Endpoint | Purpose |
|---|---|
| `GET /health` | Advisory service health |
| `POST /v1/proposals/evaluate` | Evaluate a canonical proposal |
| `POST /v1/integrations/ev-company/schedules/evaluate` | Convert and evaluate a station schedule |
| `GET /v1/audit/{audit_id}` | Retrieve an evaluation audit |
| `POST /v1/fallback/jobs` | Submit optional solver fallback |
| `GET /v1/fallback/jobs/{job_id}` | Inspect fallback status |
| `POST /v1/fallback/jobs/{job_id}/cancel` | Request cancellation |
| EV bridge `POST /v1/recommendations` | Rank candidate stations |

Use the exact snapshot, area, scenario, station and node mapping from the restored catalog. A synthetic example is useful for a contract test, but it is not a real-grid evaluation.

## Development and testing

Create a Python 3.12 environment and install the project with its development tools:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Tests that consume restored datasets carry the `artifact_integration` marker and skip in a clean source checkout. After restoring and verifying those artifacts, opt in explicitly:

```powershell
$env:GEAS_RUN_ARTIFACT_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -m artifact_integration
```

Frontend checks are defined in `dashboard/package.json`:

```powershell
Set-Location dashboard
npm ci
npm test
npm run lint
$env:DASHBOARD_SKIP_PHASE_EXPORT = '1'
npm run build
```

For this release, the clean source checkout reports 320 backend tests passed and 68 artifact-dependent tests skipped. The dashboard reports 33 tests passed across 11 test files; lint, production build and the high-severity dependency audit pass. The restored-artifact suite is intentionally not claimed as passing because the complete external data bundle is not part of Git.

Run the complete local release check after installing dependencies:

```powershell
.\scripts\verification\run_public_release_checks.ps1
```

GitHub Actions repeats the source-only backend and dashboard checks. Missing support, unknown node mappings, incomplete temporal coverage and non-finite inputs fail closed in the advisory path.

Keep one implementation per module, make runtime paths configurable, and test behavior at module boundaries. Explain units, assumptions and non-obvious decisions in comments. Avoid embedding experimental outputs, machine-specific state or credentials in source.

## Reproducing the SEGAN Revision Results

The standalone scripts under `reproducibility/` verify the latency benchmark, leakage-free calibration and gate evaluation, and matched 48-step static baselines reported in the SEGAN revision.

1. **Install the reproducibility dependencies** (adds `torch`, `scipy`, `psutil`, and `zstandard` for Python `< 3.14`):

```bash
pip install -e ".[reproducibility]"
```

2. **Restore the [SEGAN bundle](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility/tree/1af20f4aebc16ecf081e52f5656a5fd92da09c53)** with `setup.bat segan` or `./setup.sh segan`. This includes saved predictions, metadata, manifests and a scenario archive, not the training tensor cache. Default locations:
   - `GEAS_REPRO_BUNDLE_DIR`: directory containing `runs/temporal_pf_opf_full_...` and `final_twin_opf_overlay_manifest.json` (default: `./extra`).
   - `GEAS_ARCHIVE_DIR`: directory containing `*.tar.zst` scenario archives (default: `./hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040`).
   - `GEAS_REVISION_OUTPUTS_DIR`: output directory for generated parquet/JSON/CSV artifacts (default: `./revision_outputs`).
   - Optional workspace overrides for training/recovery scripts: `GEAS_DIGITAL_TWIN_ROOT`, `GEAS_DATA_ROOT`, `GEAS_RESEARCH_REPORT_PATH`, `GEAS_KAGGLE_DIR`.

3. **Replay the saved predictions** in an environment with the dependencies from step 1. Keep a pristine copy of the inputs; scripts may regenerate outputs. Full inference and retraining require additional sequence tensors.

```bash
python reproducibility/run_calibration_and_gate_eval.py --skip-inference
python reproducibility/run_static_48step_baseline.py --eval-only
python reproducibility/run_latency_benchmark.py --smoke
```

## License and attribution

The project is distributed under PolyForm Noncommercial 1.0.0. Referenced datasets, dependencies and incorporated third-party code retain their own terms; the project license does not grant redistribution rights to those materials.

Use `CITATION.cff` for software citation after verifying its authors, version and release identifier.
