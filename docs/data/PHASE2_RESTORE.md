# Phase 2 artifact restore

A GEAS checkout carries the code and the data catalog. Hugging Face carries the versioned packs. Demo, Runtime and Solver Add-on use the pinned gated Notebook 06 release. The old public Phase 1 pin and the pre-scrub Archive 8 shards are not valid restore sources. No data is downloaded by cloning, building application images or running ordinary pull request checks.

## Installer and access

[SEGAN reproduction files](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility) are public with automatic gating. Sign in and select **Agree and access repository** (Name + Email, instant approval). Revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53` contains 11 locked files (233,165,281 bytes). [Application releases](https://huggingface.co/datasets/AIsekai/GEAS_Releases) are separately gated and publicly listed; wait for approval if prompted. Use `hf auth login` or set `HF_TOKEN` in the process environment with read access. Never commit tokens.

Use `./setup.sh` or `setup.bat` with demo, runtime, solver, segan, docker-demo or docker-runtime. Docker modes restore on the host first. Install Git, Python 3.10–3.13 with pip and venv, and Docker Compose v2 for these modes. If neither a password nor .env exists, Docker launch creates an ignored .env with a random database password; otherwise provide POSTGRES_PASSWORD. Retain it with the database volume. To stop, use `docker compose -f docker-compose.advisory.yml -f docker-compose.restore.yml down`.

The segan profile uses a direct file lock, not a release archive. Run `python tools/restore_geas_artifacts.py --profile segan` after installing the pinned restore requirements. It verifies each size and SHA-256 before installing into extra/, hf_audit/ and revision_outputs/ without unpacking the scenario archive. Use `--verify-only` offline, `--dry-run` for planning, or `--local-bundle-dir PATH` with a mirror of the dataset tree. For offline installer use, prepare .venv with the pinned requirements first. Runtime verification reuses the digest-checked Hub member manifest cache or a local bundle directory. Legacy sources and Archive8_Private are not used by these installers.

## Release handoff

The catalog at `data/remote_artifacts.manifest.json` includes the SHA-256 of each checked-in lock. The three application locks use schema `geas.artifact_profile_lock.v1` and pin bundle commit `b5a054e38a2d037fffcb66d8ee35c91550036d12` in `AIsekai/GEAS_Releases`. The lock and release index were published at `e819defd7187ec40d6550e3822edc441034bced3`.

| Profile | Compressed bytes | Expanded bytes | Members |
|---|---:|---:|---:|
| Demo | 3,452,365 | 22,210,893 | 240 |
| Runtime | 327,783,404 | 1,235,051,598 | 50,251 |
| Solver Add-on | 1,260,115 | 4,799,799 | 7 |

These totals cover bundle data. The verified member manifest is a separate download. Research remains pending until a bounded preset has its own reviewed lock. The primary and combined indexes and the read-only PFNet audit are provenance references in the catalog. Application restore does not fetch them.

The Notebook 06 release namespace is `v2.0.0-alpha.4`. The original Notebook 06 locks retain their compatibility anchor `73af76959c1b0593bd5ea903e756da132992358f`. For the canonical GEAS line, the catalog pairs each exact lock digest with the reviewed code base `df010414853405f6d73076fc54b5461535428630`. The normal profile command verifies its ancestry. Explicit alternate locks use their own code anchors. Clone with full history.

Use approved gated access to AIsekai/GEAS_Releases for clean-room tests. Pass a scoped read token through HF_TOKEN for the download step. Leave all legacy repositories untouched until clean-room testing passes and the owner reviews their individual dispositions. Do not point the profile catalog at the previous local review packages or at the revoked Archive 8 objects.

## Restore

Run from the root of a fresh checkout. Install tools/requirements-restore.txt, then select **one** of demo or runtime. They are separate profiles. Use a separate checkout when switching to a profile whose files have different hashes. A conflicting local file requires review before removal.

~~~
python -m pip install -r tools/requirements-restore.txt
python tools/restore_geas_artifacts.py --profile demo --dry-run
python tools/restore_geas_artifacts.py --profile demo
python tools/restore_geas_artifacts.py --profile demo --verify-only
~~~

Use `--lock` only for an explicit owner-reviewed alternate lock. Use --local-bundle-dir for both the bundle and its members.jsonl.zst. The tool uses native hard links on the destination filesystem for atomic no-overwrite installation of each staged file. It verifies the entire archive before installing the first file and rolls back files it adds on ordinary install errors. After interruption, run again. A valid existing file is verified and reused, a missing file is restored and a changed file is refused. Directories created during a failed install may remain. The tool does not load any model, execute archive content, edit manifests or overwrite tracked Git files. Profile verification is offline. For runtime, retain the compressed member manifest locally and supply its directory.

Compose uses the same CLI. Run it explicitly before starting services. The opt-in overlay disables exact OPF queueing by default while the solver add-on is reviewed. Restore and start the application as separate commands.

~~~
docker compose -f docker-compose.advisory.yml -f docker-compose.restore.yml --profile restore run --rm geas-restore --profile demo
docker compose -f docker-compose.advisory.yml -f docker-compose.restore.yml up -d advisory-api final-twin-support evside-api dashboard
~~~

Set POSTGRES_PASSWORD outside Git. Set `ADVISORY_OPF_OVERLAY_MANIFEST_PATH` to the reviewed overlay manifest when the profile supplies one. Set `ADVISORY_SNAPSHOT_MANIFEST_PATH` only when a reviewed runtime snapshot manifest and its referenced payloads are present. The Final Twin dashboard advisory bridge maps scenario IDs to snapshot IDs. The advisory API reads snapshot payloads from a `runtime_snapshots`, `snapshots` or balanced sequence manifest. With no explicit snapshot manifest the advisory API serves its built-in demo snapshots. Keep the approved Git model registry files tracked. For acceptance, check the active model and snapshot list, open a selected region and scenario, run an advisory and check EV replay. Exact solver execution and live EV inference require separate acceptance. A green offline fixture run or HTTP health smoke does not clear the 66 external-data tests. Roll back by checking out the prior compatible code revision and its matching profile lock in a clean workspace.

## Advisory coverage in this release

The Runtime pack includes `latest_balanced_training_dataset.json` as provenance. Its referenced `balanced_temporal_sequence_manifest` Parquet is absent from the pack, so that JSON cannot initialize the advisory snapshot store in a clean checkout. Keep the built-in demo snapshot source for service startup. A model-backed advisory against the restored regions requires a separate reviewed snapshot manifest and closed payload set.

## Batch 0 scientific validation

The scientific source manifest pins one Archive 4 sequence table and five topology files from the certified index. The sequence table has 140 valid 48-step rows that join to the restored Solver Add-on. The topology comes from `zip-003`, the smallest indexed shard carrying the same five byte-identical members as `zip-001`. These commands keep recovered inputs and reports outside Git. Use an approved Hugging Face read credential with access to both datasets. Run the advisor with the advisory API dependencies and the solver with the fallback worker dependencies.

```bash
python tools/restore_geas_artifacts.py --profile solver-addon
python -m tools.restore_geas_science_inputs --output ../geas-science-inputs
python -m tools.run_geas_scientific_checks advisory --inputs ../geas-science-inputs --reports ../geas-science-results
python -m tools.run_geas_scientific_checks solver --inputs ../geas-science-inputs --reports ../geas-science-results
```

The scientific check selects a production-proxy scenario with controllable EV load and a complete 48-step sequence. Both solver engines use that scenario and its matched topology. The advisory path builds a one-row validation manifest separately from the original sequence table. This is one representative execution check. The active provisional checkpoint supplies minimum voltage and loading but omits maximum voltage, so the physics gate may reject the proposal. That is the expected fail-closed behavior for the observed run.

## Validation boundaries

Pull request CI generates synthetic Notebook 06 locks at test time. It covers both inline and external manifests, CPU archive verification and path protection on Windows and Linux. The private hosted smoke runs for the same-repository `codex/geas-turnkey-installers-and-segan-link` pull request and can run manually on the default branch after integration. It uses the scoped `GEAS_HF_READ_TOKEN` secret to fetch the reviewed Demo, then verifies its files and checks Compose endpoints. It fails when the read secret is absent. The API health checks use built-in demo snapshots. Live advisory for a restored scenario requires a compatible snapshot manifest and referenced data. Complete full scenario advisory, EV inference and exact solver acceptance separately. The Solver Add-on restores one pinned scenario input set.
