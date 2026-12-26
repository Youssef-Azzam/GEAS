<div align="center">

# Grid-EV Advisory System Plus (GEAS+)

Developed by [Youssef Abdelfatah Abdelazeem Azzam](https://github.com/Youssef-Azzam) and [Raya Fouad Mohamed El Said](https://github.com/AnsR10S)

[![CI](https://github.com/Youssef-Azzam/GEAS/actions/workflows/ci.yml/badge.svg)](https://github.com/Youssef-Azzam/GEAS/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.2-EE4C2C?logo=pytorch&logoColor=white)
[![SEGAN Bundle](https://img.shields.io/badge/Hugging%20Face-SEGAN%20bundle-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE)

</div>

GEAS+ is a grid-side decision-support platform and reproducibility codebase. It screens 48-step (24-hour, half-hourly) electric-vehicle charging schedules on synthetic low-voltage distribution digital twins.

Instead of approving schedules from raw surrogate accuracy alone, it wraps surrogate models in calibration-fit uncertainty, physics hard-block, out-of-distribution support and provisional policy gates. These route each request to `OK`, `CAUTIOUS` or `REJECT`, with hash-backed audit logs and optional AC-PF/SOCP fallback.

**Status:** research alpha (`0.1.0a1`). Advisory only: surrogate predictions, heuristic previews and dashboard states are not utility operational approval.

<div align="center">

[Quickstart](#quickstart) · [SEGAN Results](#segan-paper-headline-results) · [Reproducibility](#reproducing-the-segan-paper) · [Architecture](#system-architecture) · [Reference & Docs](#reference--docs) · [Limitations](#scope--transparent-limitations) · [Citation](#citation)

</div>

---

## Quickstart

Requirements: a full Git clone, Python 3.10–3.13 with `pip` and `venv`, and Docker Compose v2 for the Docker profiles. Run commands from the repository root. Double-click `setup.bat` or run `./setup.sh` with no arguments for a menu.

| Profile | Download | Windows | macOS / Linux | Docker launch |
|---|---|---|---|---|
| `demo` | 3.3 MiB | `setup.bat demo` | `./setup.sh demo` | `setup.bat docker-demo` / `./setup.sh docker-demo` |
| `runtime` | 313 MiB | `setup.bat runtime` | `./setup.sh runtime` | `setup.bat docker-runtime` / `./setup.sh docker-runtime` |
| `solver-addon` | 1.2 MiB | `setup.bat solver` | `./setup.sh solver` | Input files only; no worker startup |
| `segan` | 222.4 MiB (233.2 MB) | `setup.bat segan` | `./setup.sh segan` | Research files only |
| `verify` | none (offline) | `setup.bat verify [profile]` | `./setup.sh verify [profile]` | Default profile: `demo` |

- Each restore uses a local `.venv` and verifies file sizes and SHA-256 hashes. Choose `demo` **or** `runtime` per checkout.
- The [SEGAN bundle](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility) is gated with instant automatic access (`gated=auto`): sign in, select **Agree and access repository** (Name + Email), then run `hf auth login` or set `HF_TOKEN` in the process environment. The [application releases](https://huggingface.co/datasets/AIsekai/GEAS_Releases) are gated separately; wait for approval if prompted. Never commit tokens.
- Docker modes start the [dashboard](http://localhost:4174), [advisory API](http://localhost:8088/health), [support service](http://localhost:5178/health) and [EV bridge](http://localhost:8090/health). Details: [docs/data/PHASE2_RESTORE.md](docs/data/PHASE2_RESTORE.md).

---

## SEGAN Paper Headline Results

Manuscript: *Evidence-Gated Temporal Surrogates for Grid-Side Electric-Vehicle Charging Advisory in Low-Voltage Digital Twins* (under revision). Held-out test split: 6,028 schedules on 395 unseen LV networks, 37.1% truly SAFE.

| Model | Raw FSR<sub>non-safe</sub> | Gated FSR<sub>non-safe</sub> | Gated FSR<sub>violation</sub> | OK coverage | True-SAFE approval |
|---|---:|---:|---:|---:|---:|
| `EdgeTemporalPFNet` | 19.93% | 0.47% | 0.29% | 14.71% | 38.90% |
| `HistGB-Regressor (Tier A+B)` | 22.17% | 1.85% | 0.12% | 29.38% | 76.14% |

"Gated" means calibration-gated with unlocked UQ and physics gates.

**Single-host CPU decision latency** (Intel Core i7-4510U, 2 physical / 4 logical cores, 7.9 GB RAM):

| Path | Median | Ratio to GEAS+ end-to-end |
|---|---:|---:|
| GEAS+ end-to-end | 1,210 ms | 1× |
| GEAS+ core (without uncached feature builder) | 73.1 ms | n/a |
| Uncached 48-step AC-PF | 24,921 ms (24.9 s) | 20.6× |
| 48-step SOCP repair + post-PF | 31,223 ms (31.2 s) | 25.8× |

**Offline SOCP bridge audit:** of 246 solved and tight candidates, 200 pass the engineering energy-conservation tolerance (10⁻³ kWh floor), including 46 under the strict 10⁻⁶ kWh cutoff.

---

## Reproducing the SEGAN Paper

**1. Install the reproducibility dependencies** (adds `torch>=2.2`, `scipy>=1.11`, `psutil>=5.9`, and `zstandard>=0.22` for Python < 3.14):

```bash
python -m pip install -e ".[reproducibility]"
```

**2. Restore the 11-file bundle** (222.4 MiB / 233.2 MB, pinned revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53`). Sign in to Hugging Face first (see Quickstart). Either use the locked installer, which verifies every file against `data/manifests/geas-segan.lock.json`:

```bash
./setup.sh segan          # Linux / macOS
setup.bat segan           # Windows
```

or download directly and check `SHA256SUMS.txt`:

```bash
pip install -U huggingface_hub
huggingface-cli download AIsekai/GEAS_SEGAN_Reproducibility --repo-type dataset --revision 1af20f4aebc16ecf081e52f5656a5fd92da09c53 --local-dir .
sha256sum -c SHA256SUMS.txt
```

On Windows PowerShell, check the hashes with:

```powershell
Get-Content SHA256SUMS.txt | Where-Object { $_ -match '^[0-9a-fA-F]{64}\s+' } | ForEach-Object {
    $expected, $relPath = $_ -split '\s+', 2
    $actual = (Get-FileHash -Algorithm SHA256 -Path $relPath.Trim()).Hash.ToLowerInvariant()
    if ($actual -ne $expected.ToLowerInvariant()) {
        throw "SHA-256 mismatch for $relPath (expected $expected, got $actual)"
    }
    Write-Output "OK  $relPath"
}
```

**3. Run the scripts.** Keep a pristine copy of the inputs; scripts may regenerate outputs.

```bash
python reproducibility/run_calibration_and_gate_eval.py --skip-inference
python reproducibility/run_static_48step_baseline.py --eval-only
python reproducibility/run_latency_benchmark.py --smoke      # fast check
python reproducibility/run_latency_benchmark.py              # full benchmark
```

> The 11-file bundle covers the latency benchmark and all frozen-prediction calibration, gate-ablation, bootstrap/permutation and matched 48-step static-vs-temporal comparisons. Stage 1 inference and static-baseline retraining need the multi-gigabyte per-sequence `.pt` tensor cache, which is **not** in the bundle. See the script reference below.

---

## System Architecture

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

GEAS+ is one source repository with separate runtime processes. Docker separates workloads with different memory and execution needs; the processes are not independent source-ownership boundaries. Advisory policy should not depend on presentation code, and model inference should not assign operational approval on its own.

---

## Reference & Docs

<details>
<summary><b>11-File SEGAN Reproducibility Bundle Manifest</b></summary>

<br>

Source: [`AIsekai/GEAS_SEGAN_Reproducibility`](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility), revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53`, release `SEGAN-D-26-04366`, `gated=auto`. Verified against the Hub API and `data/manifests/geas-segan.lock.json`.

| # | Path | Bytes | MiB | SHA-256 | Consumer |
|---:|---|---:|---:|---|---|
| 1 | `extra/final_twin_clean_scenario_policy.json` | 96,209,014 | 91.75 | `e8c6c9e34cf7d9940da38b87ec98c52d93cf1453bfc8020a8cc6f6b9e09112a2` | Scenario-policy pool counts (59,430 records / 4,245 areas) |
| 2 | `extra/final_twin_opf_overlay_manifest.json` | 584,210 | 0.56 | `83024362faaab8344718b54676ddeef9c9140671edf087c4db701ec5d54ba48a` | `run_latency_benchmark.py`; OPF bridge audit (246 → 200 / 46) |
| 3 | `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_sequence_manifest.csv` | 63,714,034 | 60.76 | `3b8b98568d4a4bf149a210597738b6256996d843d7575e527fe3c2dc462b9134` | `run_calibration_and_gate_eval.py`, `run_static_48step_baseline.py` |
| 4 | `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_torch_model_predictions.csv` | 20,117,695 | 19.19 | `5341626ce89d150f87d4560b95b22ada173ec0f7e79fae10205ab9260b5117b9` | `run_calibration_and_gate_eval.py`, `run_static_48step_baseline.py` (CUDA parity) |
| 5 | `hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040/batch-0001/zip-040.part-0001-of-0001.tar.zst` | 23,001,653 | 21.94 | `6ba7848e365186a948694ce517311186a22d77e10b5d478ccef17bfd527c4672` | `run_latency_benchmark.py` (48-step scenarios and topologies) |
| 6 | `revision_outputs/cal_predictions_full.parquet` | 8,144,756 | 7.77 | `d80786a9b1dc67a07e37c4602a6c4a026a385654c364150a7474afbf65f559b9` | `run_calibration_and_gate_eval.py --skip-inference` |
| 7 | `revision_outputs/honest_calibration.json` | 8,733 | 0.01 | `10b05ecd9e2e23980f1fee87d38e2d51854021df19d3ce805e5d191d056c1695` | `run_static_48step_baseline.py --eval-only` |
| 8 | `revision_outputs/static_baseline_run_meta.json` | 3,316 | <0.01 | `5a689df10c5ff443539adc553132a407a3c55ee8ad0d52319142bc4ddb16c966` | `run_static_48step_baseline.py --eval-only` |
| 9 | `revision_outputs/static_baseline_test_predictions.parquet` | 12,502,294 | 11.92 | `ebe29aa6f1eea81d9a4c8dbe22e27f5ac11f350a66f844b98b3eb2c73817fc8c` | `run_static_48step_baseline.py --eval-only` |
| 10 | `revision_outputs/test_predictions_full.parquet` | 8,746,367 | 8.34 | `f9c1d4e7fbc57b1ea0911f69de0d332c4c9de122c8b21d23c9e4372625218955` | Both `--skip-inference` / `--eval-only` runs |
| 11 | `revision_outputs/train_ev_peak_envelope.json` | 133,209 | 0.13 | `c5230ca0276c9707beda37999c16c876b5b2261acd8e34472724cfde64b4bc98` | Both `--skip-inference` / `--eval-only` runs |

Root metadata files (not in the lock): `MANIFEST.json` (2,521 B, git blob `185ef92d...`) and `SHA256SUMS.txt` (1,363 B, git blob `e1dacf9c...`).

**Totals and units** (MiB = 2²⁰ bytes, MB = 10⁶ bytes):

| Set | Bytes | MiB | MB |
|---|---:|---:|---:|
| 11 locked data artifacts | 233,165,281 | 222.36 | 233.17 |
| 11 artifacts + `MANIFEST.json` + `SHA256SUMS.txt` | 233,169,165 | 222.37 | 233.17 |
| All 15 Hub files (incl. `README.md` 4,409 B and `.gitattributes` 2,822 B) | 233,176,396 | 222.37 | 233.18 |

The paper and this repository report the bundle as `222.4 MiB (233.2 MB)`.

</details>

<details>
<summary><b>Full Reproducibility Script Reference</b></summary>

<br>

**Lightweight bundle mode vs. full tensor cache.** The 222.4 MiB bundle supports `run_latency_benchmark.py`, `run_calibration_and_gate_eval.py --skip-inference` and `run_static_48step_baseline.py --eval-only`. Running `run_calibration_and_gate_eval.py` without `--skip-inference`, or `run_static_48step_baseline.py` without `--eval-only`, needs the per-sequence `.pt` cache under `extra/runs/temporal_pf_opf_full_20260531T194317Z/cache/sequences/`, which is not in the bundle.

**Environment variables**

| Variable | Meaning | Default |
|---|---|---|
| `GEAS_REPRO_BUNDLE_DIR` | Directory containing `runs/temporal_pf_opf_full_20260604T030957Z/` and `final_twin_opf_overlay_manifest.json` | `./extra` |
| `GEAS_ARCHIVE_DIR` | Directory containing `*.tar.zst` scenario archives | `./hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040` |
| `GEAS_REVISION_OUTPUTS_DIR` | Directory containing or receiving generated parquet/JSON/CSV outputs | `./revision_outputs` |

Optional workspace overrides for training and recovery scripts: `GEAS_DIGITAL_TWIN_ROOT`, `GEAS_DATA_ROOT`, `GEAS_RESEARCH_REPORT_PATH`, `GEAS_KAGGLE_DIR`.

#### `reproducibility/run_latency_benchmark.py`

```bash
python reproducibility/run_latency_benchmark.py --smoke   # 2 scenarios x 2 repeats per path; Path 3 warm-up capped to 1
python reproducibility/run_latency_benchmark.py           # 50 timed runs for Paths 1a/1b/2, 10 for Path 3, 3 warm-ups each
```

- **Flags:** `--smoke`, `--n-runs` (50), `--n-socp-runs` (10), `--n-scenarios` (10; smoke forces 2), `--warmup` (3), `--socp-warmup` (3; smoke caps to 1), `--socp-timeout` (120 s), `--seed` (20260615), `--paths` (`"1,2,3"`), `--out-dir` (`revision_outputs/`), `--results-md` (`LATENCY_BENCHMARK_RESULTS.md`).
- **Inputs:** `hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040/batch-0001/zip-040.part-0001-of-0001.tar.zst`; `outputs/advisory/model_registry/edge_temporal_pfnet_20260604_provisional/edge_temporal_pfnet_best.pt` (copied to a temp dir); `extra/final_twin_opf_overlay_manifest.json`.
- **Outputs:** `revision_outputs/latency_benchmark_raw.csv`, `revision_outputs/latency_benchmark_meta.json`, `LATENCY_BENCHMARK_RESULTS.md`.

#### `reproducibility/run_calibration_and_gate_eval.py`

```bash
python reproducibility/run_calibration_and_gate_eval.py --skip-inference           # Stages 2-4 from the bundle
python reproducibility/run_calibration_and_gate_eval.py --smoke --skip-inference   # 5 cal + 5 test, n-boot=200 -> revision_outputs/smoke_gate_eval/
python reproducibility/run_calibration_and_gate_eval.py                            # adds Stage 1 CPU inference; needs the .pt cache
```

- **Flags:** `--skip-inference`, `--smoke`, `--resume` / `--no-resume` (default `--resume`), `--n-boot` (10000; 200 with `--smoke`), `--n-signflip` (100000; 2000 with `--smoke`), `--seed` (20260604), `--save-every` (250), `--threads`.
- **Inputs (`--skip-inference`):** `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_sequence_manifest.csv`, `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_torch_model_predictions.csv`, `revision_outputs/cal_predictions_full.parquet`, `revision_outputs/test_predictions_full.parquet`, `revision_outputs/train_ev_peak_envelope.json`, `outputs/advisory/model_registry/edge_temporal_pfnet_20260604_provisional/calibration.json`.
- **Outputs:** `revision_outputs/honest_calibration.json`, `revision_outputs/gate_comparison_table.csv`, `GATE_AND_CALIBRATION_RESULTS.md` (under `revision_outputs/smoke_gate_eval/` with `--smoke`).

#### `reproducibility/run_static_48step_baseline.py`

```bash
python reproducibility/run_static_48step_baseline.py --eval-only                   # Stage 3 from the bundle
python reproducibility/run_static_48step_baseline.py                               # extraction + training + evaluation; needs the .pt cache
python reproducibility/run_static_48step_baseline.py --skip-extract                # reuse revision_outputs/static_features_cache/
python reproducibility/run_static_48step_baseline.py --skip-extract --include-rf
python reproducibility/run_static_48step_baseline.py --smoke                       # 20 train + 5 cal + 5 test; cannot combine with --eval-only
```

- **Flags:** `--eval-only`, `--smoke` (mutually exclusive with `--eval-only`), `--skip-extract`, `--resume` / `--no-resume` (default `--resume`), `--include-rf`, `--class-weight {balanced,none}` (balanced), `--skip-ablation`, `--n-boot` (10000; 200 with `--smoke`), `--cluster {sequence,area}` (sequence), `--chunk-size` (1000), `--workers` (4), `--out-dir`.
- **Inputs (`--eval-only`):** `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_sequence_manifest.csv`, `extra/runs/temporal_pf_opf_full_20260604T030957Z/temporal_torch_model_predictions.csv`, `revision_outputs/static_baseline_test_predictions.parquet`, `revision_outputs/static_baseline_run_meta.json`, `revision_outputs/test_predictions_full.parquet`, `revision_outputs/honest_calibration.json`, `revision_outputs/train_ev_peak_envelope.json`.
- **Outputs:** `revision_outputs/static_vs_temporal_comparison.csv`, `revision_outputs/static_vs_temporal_paired_tests.csv`, `revision_outputs/static_baseline_run_meta.json`, `STATIC_BASELINE_48STEP_RESULTS.md`.

Restore CLI (after `pip install -r tools/requirements-restore.txt`):

```bash
python tools/restore_geas_artifacts.py --profile segan
python tools/restore_geas_artifacts.py --profile segan --verify-only   # offline re-verification
```

</details>

<details>
<summary><b>Repository Structure & Canonical Source Map</b></summary>

<br>

```text
GEAS/
├── .github/workflows/        # ci.yml, phase2-private-smoke.yml
├── apps/                     # Migration target: thin app adapters
├── canonicalization_lib/     # Shared canonical transformer utilities
├── config/, configs/         # Equipment/phase configs, shard configs
├── dashboard/                # React 19 + Vite 7 + TypeScript dashboard
├── data/                     # Restore target, artifact catalog and locks
│   ├── manifests/            # geas-{demo,runtime,segan,solver-addon}.lock.json, geas-scientific-smoke.sources.json
│   └── remote_artifacts.manifest.json   # schema grid_ev_remote_artifacts.v3
├── deploy/
├── docker/                   # Dockerfiles and pinned requirements
├── docs/                     # api/, architecture/, data/, decisions/, deployment/, limitations/, model-cards/, operations/
├── implementation_root/      # Canonical Python runtime and research code
│   ├── advisory_service/     # Contracts, feature builder, registry, UQ/OOD/physics gates, policy, audit
│   ├── solver/               # Pandapower AC-PF and branch-flow SOCP integration
│   ├── scenario_factory/
│   ├── surrogate/            # opf_ac_ev/, pf_opf_v2/
│   └── ...                   # config, label_bank, model_validation, opf, tools, topology
├── outputs/advisory/
│   ├── fallback_jobs/fallback-e5768df3dc2247c5/   # Rejected exact-fallback test fixture (31 files)
│   └── model_registry/                            # Provisional PF + repair-candidate OPF registry (7 files)
├── packages/                 # Migration target: surrogate_runtime
├── pipelines/
├── reproducibility/          # 3 standalone SEGAN scripts
├── rootbox/                  # Early phase 1-3 ingestion/canonicalization/bridge archive
├── schema/                   # bridge_schema.sql, canonical_schema.sql
├── scripts/                  # Runtime, pipeline, audit and dev utilities (dev/, verification/, archive/)
├── specs/
├── src/                      # Ingestion, canonicalization, phase0-5, grid_advisory, evside_advisory_bridge
├── tests/                    # 88 pytest test modules
├── tools/                    # setup_geas.py, restore_geas_artifacts.py, restore_geas_science_inputs.py, run_geas_scientific_checks.py
├── docker-compose.advisory.yml, docker-compose.digitalocean.yml, docker-compose.restore.yml
├── setup.sh, setup.bat       # Turnkey installers
├── CITATION.cff, LICENSE, DATA_ACCESS.md, pyproject.toml, ...
```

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
| `tools/` | Turnkey setup, artifact restore, scientific smoke checks |
| `reproducibility/` | SEGAN revision scripts |
| `tests/` | Backend contracts, policy, pipeline and integration tests |
| `docker/` | Runtime images and dependency definitions |
| `apps/`, `packages/`, `pipelines/` | Migration destinations; some copied implementations are not yet canonical |

**Migration note:** do not edit a copied module under `apps/` or `packages/` and assume the deployed entrypoint uses it. Follow the import from the runtime command until migration is complete.

</details>

<details>
<summary><b>Bundled Model Registry & Checkpoints</b></summary>

<br>

Seven files in `outputs/advisory/model_registry/` (1,395,878 bytes / 1.33 MiB). All SHA-256 hashes match `data/remote_artifacts.manifest.json`.

| Path | Bytes | SHA-256 | Role and metadata |
|---|---:|---|---|
| `active_model_manifest.json` | 143 | `bb7e540ec5deaeb817040fe336a634c987e9689ed2096d1be73b1f380e3fbde5` | Points the active model to `edge_temporal_pfnet_20260604_provisional/model_manifest.json` |
| `edge_temporal_pfnet_20260604_provisional/edge_temporal_pfnet_best.pt` | 1,192,584 | `86b9e45699b36b553d9927c1c823b1d2a5ad2e6e36d41815081d85abf2f627ae` | Primary PF surrogate checkpoint (`epoch=17`, `node_dim=31`, `edge_dim=26`, `horizon_steps=48`) |
| `edge_temporal_pfnet_20260604_provisional/model_manifest.json` | 4,783 | `963bc971055c787639d1db0190af70b5f15229756d51c9ed3b34a557153346f9` | `promotion_status: "provisional"`, `acceptance_status: "unaccepted"`, `feature_schema_hash: "0e853ecbe08311d2"`, 3,772 areas / 56,697 sequences (`leakage_detected: false`); links `calibration_hash` and `ood_support_hash` |
| `edge_temporal_pfnet_20260604_provisional/calibration.json` | 506 | `8c90c1fe89728efe6f52fe60580fac6004773541004dd7ba9457e82664fed6f5` | `fit_split: "calibration"`, 364 areas, 5,767 sequences, 276,816 step rows, `q=0.95`; `voltage_q=0.029316425323486328`, pooled `loading_q=21.01826248168945` (`line_loading_q=14.7905`, `trafo_loading_q=24.8541`) |
| `edge_temporal_pfnet_20260604_provisional/ood_support.json` | 131,002 | `2c37fe537559bebc18bbbb34e8a33123b86967bb0e12a71cf472dc8bad55bc02` | `split: "train"`, `area_count: 2629`, `n_train_sequences: 39367`, `max_ev_kw: 2085.02`, `p95_ev_kw: 825.10`, `p99_ev_kw: 1168.87`, `median_ev_kw: 298.84`, 36 scenario families |
| `edge_temporal_opfnet_20260618_repair_candidate/edge_temporal_opfnet.pt` | 65,027 | `8e820ba2554f59c8087de92cdaee8e3fafd040e607bbf1b3153329381ff433ec` | OPF repair-candidate checkpoint (`model_role: "repair_candidate"`, `model_tier: "proof"`) |
| `edge_temporal_opfnet_20260618_repair_candidate/model_manifest.json` | 1,833 | `b14e230f2df537ba1c9b6ed6fa68fdc22ea24a60e4868a921d2359409db3739c` | `promotion_status: "candidate"`, `acceptance_status: "unaccepted"`, 3,765 areas / 132,800 scenario rows (`leakage_free: true`); not an active primary PF model |

</details>

<details>
<summary><b>Methods, Capabilities & Data Architecture</b></summary>

<br>

**Capabilities**

- Geographic exploration of secondary areas, representative topology, stations and scenarios.
- Intake of a station charging schedule with 48 half-hour steps.
- PF surrogate inference adapters with feature-schema and model-manifest checks.
- Uncertainty, training-support, predicted-physics and model-promotion gates.
- Advisory responses with a verdict, reason codes, provenance, audit identifier and timing metadata.
- EV-side recommendation modes: live checkpoint inference, replay evidence, and portable/unavailable operation.
- Optional queued OPF/AC-PF fallback and exact cached-evidence matching.

**Methods**

- **PF surrogates:** regression over bus voltage and line/transformer loading. The temporal code includes persistence and time-index means, ridge and histogram gradient-boosting baselines, MLP/RNN/temporal-CNN models, graph-recurrent and diffusion variants, and edge-aware temporal PF networks. Runtime inputs are checked against a feature schema and must exclude solved target columns.
- **OPF surrogates:** predict optimized charging quantities. Comparators include the unchanged schedule, time/family means, linear regression, tree ensembles, conservative delta estimates and neural/graph models. Changed-schedule subsets are evaluated separately. The OPF feature contract rejects target leakage.
- **Labels:** pandapower AC power flow supplies physical labels. OPF labeling uses optimization and post-control validation. Solver convergence, constraint satisfaction and advisory acceptance are separate results.
- **EV-side RL:** a MaskablePPO actor adapter ranks candidate stations and attaches grid-risk information, or returns replay/portable evidence when the checkpoint or mappings are unavailable. It does not solve PF/OPF or establish closed-loop grid safety.
- **Evaluation:** report voltage/loading error for regression; derive safe/near/violation labels with documented thresholds and report violation recall, false-safe rate and confusion matrices. Do not describe MAE as a classification accuracy.

**Data tiers** (`data/remote_artifacts.manifest.json`, schema `grid_ev_remote_artifacts.v3`; see [PHASE2_RESTORE.md](docs/data/PHASE2_RESTORE.md))

| Tier / profile | Access | Source | Size and members |
|---|---|---|---|
| Bundled in Git | in repo | `outputs/advisory/model_registry/`, `outputs/advisory/fallback_jobs/fallback-e5768df3dc2247c5/` | 7 registry files (1.33 MiB) + 31 fixture files |
| `segan` | `gated=auto` | `AIsekai/GEAS_SEGAN_Reproducibility` (`1af20f4a...`) | 222.4 MiB (233.2 MB), 11 files |
| `demo` | gated | `AIsekai/GEAS_Releases` (`b5a054e3...`) | 3.45 MB compressed / 22.21 MB expanded, 240 members |
| `runtime` | gated | `AIsekai/GEAS_Releases` (`b5a054e3...`) | 327.78 MB compressed / 1.24 GB expanded, 50,251 members |
| `solver-addon` | gated | `AIsekai/GEAS_Releases` (`b5a054e3...`) | 1.26 MB compressed / 4.80 MB expanded, 7 members |
| `research` | pending; no lock shipped | `data/manifests/geas-research.lock.json` (pending) | Raw simulation lake and `.pt` tensor cache |
| `external` | public, ungated | [`AIsekai/lv-twin-checkpoints`](https://huggingface.co/datasets/AIsekai/lv-twin-checkpoints), revision `07bd46d2b3caae056e04b012ef6801debcae8c10` | 910 Hub entries of distributed scenario/solver artifacts; not a complete application restore package |

Large data and training runs are external to Git. See [DATA_ACCESS.md](DATA_ACCESS.md) for the collection and archive layout. The application expects restored content under `data/`, `outputs/advisory/model_registry/`, `deploy/runtime/` and `dashboard/public/data/`. Browser profiles, cookies, private logs and credentials are never dataset inputs. For system design, see [SYSTEM_ARCHITECTURE.md](docs/architecture/SYSTEM_ARCHITECTURE.md).

</details>

<details>
<summary><b>Running with Docker, API Contracts & Development Tests</b></summary>

<br>

**Docker Compose** (after restoring the runtime artifacts):

```powershell
.\scripts\dev\initialize_local_env.ps1
docker compose -f docker-compose.advisory.yml config --quiet
docker compose -f docker-compose.advisory.yml up -d --build postgres redis advisory-api final-twin-support evside-api dashboard
docker compose -f docker-compose.advisory.yml ps
```

Default local ports: dashboard `http://localhost:4174`, advisory API `http://localhost:8088`, support `http://localhost:5178`, EV bridge `http://localhost:8090`. Images use Python 3.12 and Node 22.

The fallback worker is not in that command. A queued fallback is not a completed result. Start the worker only when its inputs, memory budget and solver dependencies are available:

```powershell
docker compose -f docker-compose.advisory.yml up -d --build opf-fallback-worker
```

Stop the stack without deleting database volumes:

```powershell
docker compose -f docker-compose.advisory.yml down
```

Local Compose credentials and published ports are development settings. Use the environment-driven deployment configuration and reviewed access controls for a public service.

**API contracts**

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

Use the exact snapshot, area, scenario, station and node mapping from the restored catalog. A synthetic example is fine for a contract test but is not a real-grid evaluation.

**Development and tests** (Python 3.12 environment):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Tests that need restored datasets carry the `artifact_integration` marker and skip in a clean checkout. After restoring and verifying the artifacts, opt in:

```powershell
$env:GEAS_RUN_ARTIFACT_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -m artifact_integration
```

Dashboard checks (defined in `dashboard/package.json`):

```powershell
Set-Location dashboard
npm ci
npm test
npm run lint
$env:DASHBOARD_SKIP_PHASE_EXPORT = '1'
npm run build
```

Full local release check:

```powershell
.\scripts\verification\run_public_release_checks.ps1
```

Earlier release run: 320 backend tests passed and 68 artifact-dependent tests skipped; the dashboard reported 33 tests passed across 11 test files, with lint, build and the high-severity dependency audit passing. The restored-artifact suite is not claimed as passing. GitHub Actions (`ci.yml`) runs offline restore tests on Ubuntu and Windows, the backend on Python 3.12, and the dashboard on Node 22. Missing support, unknown node mappings, incomplete temporal coverage and non-finite inputs fail closed in the advisory path.

</details>

<details id="scope--transparent-limitations">
<summary><b>Scope & Transparent Limitations</b></summary>

<br>

These match `paper_main.tex` and [docs/limitations/TRUTH_BOUNDARIES.md](docs/limitations/TRUTH_BOUNDARIES.md).

- **Advisory only.** Predictions, heuristic previews and dashboard states are not utility operational approval or direct charger actuation.
- **Synthetic, load-only networks.** All 3,772 areas are synthetic street-routed 0.4 kV digital twins (PyLoVo/SimBench-parameterized, built from UKPN open data), not measured cable inventories. No PV or distributed generation is modeled, so upper-voltage (v<sub>max</sub>) gating is deferred.
- **Balanced positive-sequence AC-PF.** Labels come from balanced positive-sequence pandapower Newton-Raphson solves (10⁻⁸ MVA tolerance, flat 1.02 p.u. slack on the LV root bus, analytical transformer loading). Three-phase unbalance is omitted.
- **Concentrated EV placement.** Across 51,162 train/cal/test sequences, 99.79% place EV load on at most one node (91.68% on one, 8.11% on none, 0.21% on two). Results do not validate spatially distributed multi-node EV loading along long feeders.
- **Exact base load assumed offline.** No AMI forecast-error propagation into UQ calibration.
- **Provisional lock.** The bundled `EdgeTemporalPFNet` checkpoint is `provisional`, so the live policy engine forces `CAUTIOUS` (0% `OK`) until a model meets final approval criteria (FSR ≤ 5%). Even unlocked, the gates route 51.3% (`EdgeTemporalPFNet`) or 42.0% (`HistGB-Reg A+B`) of test schedules to `CAUTIOUS`.
- **UQ coverage is empirical.** Per-step calibration quantiles give about 95% step coverage (94.91% joint for `EdgeTemporalPFNet`), but worst-case 48-step schedule coverage drops to 88.12% joint (81.49% all-48 joint). This is not a formal schedule-level guarantee.
- **OOD area check inactive on unseen-area splits.** Test areas are disjoint from train areas by design, so the area-membership check is excluded offline. Only a synthetic peak-EV envelope stress test covers it.
- **Empty `INFEASIBLE` class.** Non-convergent AC-PF runs were filtered out, so surrogates were never evaluated on `INFEASIBLE` cases.
- **Offline SOCP audit and UI previews.** The 246-candidate SOCP bridge audit (200 tolerance-accepted, 46 strict) is offline and relies on spanning-tree radialization on 98% meshed areas, which needs full-network AC-PF post-validation. The dashboard's conservative and repair schedule curves are deterministic heuristics, **not** live inference from the bundled `EdgeTemporalOPFNet` checkpoint.
- **Model and benchmark caveats.** `EdgeTemporalPFNet` has a 1-hop message-passing receptive field (median feeder depth is 17 hops). Training logs did not record the GPU model or per-epoch cap. Fitted `HistGB` estimators were not serialized, so `HistGB` latency was not timed. Latency ran on 10 small recovery areas (median 29 buses vs. 68-bus fleet median), so AC-PF/SOCP timings are lower bounds for median-size networks.
- **Runtime pack coverage.** The `runtime` pack includes `latest_balanced_training_dataset.json` for provenance only, without its referenced balanced parquet. Service startup uses built-in demo snapshots unless a reviewed snapshot manifest and closed payload set are supplied.
- **EV-side services have no safety authority.** The EV-side RL bridge ranks candidate stations only.

</details>

---

## Citation

```bibtex
@article{abdulaziz2026evidencegated,
  title   = {Evidence-Gated Temporal Surrogates for Grid-Side Electric-Vehicle Charging Advisory in Low-Voltage Digital Twins},
  author  = {{Abdul Aziz}, Raya Fouad Mohamed El Said and {Azzam Mohamed}, Youssef Abdelfatah Abdelazeem and Mohamed, Samer Ibrahim},
  journal = {Sustainable Energy, Grids and Networks},
  year    = {2026},
  note    = {Manuscript under revision. Code: \url{https://github.com/Youssef-Azzam/GEAS}; Reproducibility bundle: \url{https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility}},
  url     = {https://github.com/Youssef-Azzam/GEAS}
}
```

[`CITATION.cff`](CITATION.cff) credits both software authors and has a `preferred-citation` block for the SEGAN manuscript with all three authors.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE) (`LicenseRef-PolyForm-Noncommercial-1.0.0`). Required notice: `Copyright (c) 2026 Youssef Azzam.` Commercial use requires separate written permission. Upstream datasets, dependencies and third-party code retain their own licenses; this license does not grant redistribution rights to them.
