---
language:
  - en
tags:
  - power-systems
  - electric-vehicles
  - digital-twin
  - graph-neural-networks
  - power-flow
  - optimal-power-flow
  - research
---

# GEAS+ research and runtime artifacts

This card documents the sanitized Hugging Face companion releases for Grid-EV Advisory System Plus, including the live SEGAN reproducibility bundle ([AIsekai/GEAS_SEGAN_Reproducibility](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility)) and the versioned application release packs ([AIsekai/GEAS_Releases](https://huggingface.co/datasets/AIsekai/GEAS_Releases)).

## Access and revision pins

[SEGAN reproduction files](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility) are published with automatic gating (`gated=auto`). Sign in and select **Agree and access repository** (Name + Email, instant approval). Revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53` contains 11 locked artifact files (`222.4 MiB` / `233,165,281` bytes) under `extra/`, `hf_audit/`, and `revision_outputs/`, accompanied by `MANIFEST.json` and `SHA256SUMS.txt` for checksum verification. [Application releases](https://huggingface.co/datasets/AIsekai/GEAS_Releases) are separately gated and publicly listed; wait for approval if prompted. Use `hf auth login` or set `HF_TOKEN` in the process environment with read access. Never commit tokens.

Demo, runtime and solver-addon use release commit `b5a054e38a2d037fffcb66d8ee35c91550036d12`. The separate segan profile restores saved results, not training tensors. See [restore instructions](data/PHASE2_RESTORE.md).

## Dataset purpose

GEAS+ investigates how proposed electric-vehicle charging schedules affect representative distribution networks. It combines spatial network context, time-dependent demand and charging inputs, generated scenarios, power-flow labels and surrogate-model evaluation. The application links a station schedule to its network context, estimates electrical risk and routes unsupported or uncertain cases to further checks.

The data supports PF regression, derived safety-event evaluation, OPF schedule-repair research, and an interactive grid-advisory demonstration. EV-side reinforcement learning ranks stations; it is not the physical grid solver.

## Related existing collection

Distributed scenario/solver artifacts are already available in [AIsekai/lv-twin-checkpoints](https://huggingface.co/datasets/AIsekai/lv-twin-checkpoints). Revision `07bd46d2b3caae056e04b012ef6801debcae8c10` was inspected when preparing this card. Reference that collection rather than silently duplicating it. A scenario warehouse and an application runtime bundle serve different purposes.

## Data sources and construction

The project's pipelines use selected UK Power Networks network/demand context, Optimise Prime charging/load evidence, SimBench references and profiles, Dundee charging-session evidence, and spatial inputs such as roads, boundaries and property-location records. Each released group must identify the exact source tables and versions it consumes. Data present in the archive but unused by an experiment must not be attributed to that experiment.

Processing includes schema and unit normalization, identifier/spatial mapping, representative feeder construction, temporal demand/EV scenario generation, AC-PF simulation and optional OPF with post-control validation. Some charging and network relationships are synthesized or inferred. Generated topology is not an observed utility cable map, and station-level traces are not a per-car session ledger.

## Release organization

Publish a manifest that separates these groups:

- Runtime assets: curated scenario/topology/chart payloads, selected model artifacts and their calibration/support metadata, mapping tables, and EV bridge inputs.
- Research data: scenario indexes, graph/time-series inputs, PF/OPF targets and explicit split assignments.
- Model/evaluation evidence: checkpoint identity, preprocessing, training configuration, metrics, timing conditions and limitations.

Large research archives are optional for a curated runtime. The manifest must distinguish required, optional and unavailable groups. Keep model binaries in a suitably documented model or artifact repository; do not treat weights as tabular observations.

## Records, units and provenance

There is no single universal row schema across all source and derived files. Preserve the actual schema of each Parquet/CSV/JSON artifact and provide a per-group dictionary. Where present, document:

| Field family | Meaning and required qualification |
|---|---|
| Snapshot, area, scenario and station identifiers | Join keys with their exact mapping scope; IDs are not interchangeable |
| Step/time | Typically 48 half-hour slots for the advisory schedule; identify other source resolutions explicitly |
| Active/reactive power | State kW/MW and kvar/Mvar per field and whether the value is requested, observed, simulated or predicted |
| Bus voltage | Per-unit value and base/aggregation definition |
| Line/transformer loading | Percentage of the modeled rating; identify the equipment or aggregation |
| Original/candidate schedules | Distinguish requested schedule, heuristic preview, surrogate prediction and exact optimized candidate |
| Solver/validation status | Separate solve completion, AC-PF completion, constraint satisfaction and policy acceptance |
| Model/source metadata | Generating revision, source hash, feature schema, calibration/support version and fixture/replay status |

Do not silently substitute missing fields with zero. Preserve unavailable values and reason codes. Include a small, de-identified schema example with the final manifest rather than inventing sample measurements.

## Evaluation and splits

Keep training, calibration, validation and final test partitions explicit. Report split unit and leakage controls: related timesteps, stations, scenarios and areas must not cross partitions unnoticed. Cross-region/generalization claims need held-out areas, not only random rows from the same network.

PF metrics should include voltage/loading regression error and separately defined safety-event metrics such as violation recall and false-safe rate. OPF metrics should include a no-op baseline, changed-schedule performance, energy differences and independent constraint validation. Uncertainty metrics should include coverage and interval width. Runtime results must state hardware, cold/warm execution and caching.

Scenario-level OPF models intended to replace a solver must not use post-solver quantities such as convergence counts or optimization slack as inference inputs. Recheck affected experiments before making pre-solver performance claims. No global accuracy, speedup or operational-acceptance number is assigned by this card.

## Intended use and limitations

Suitable uses include research reproduction, model comparison, uncertainty/safety evaluation and educational visualization. The collection is not authorization to control a utility network or proof of operational deployment.

PF/OPF surrogates are approximations. Solver success is not physical feasibility. A rejected candidate remains rejected even if one metric improves. A browser repair heuristic is not checkpoint inference. EV recommendations, replay records and screenshots do not establish closed-loop operational performance.

Coverage is determined by released artifacts and their support manifests. Some sources are aggregated, representative or synthetic, and scenario summaries may not justify station-level conclusions. Missing observations and unavailable model support must remain explicit.

## Privacy, licensing and access

Publish only sanitized, permission-cleared artifacts. Exclude browser profiles, cookies, history, authentication state, private operational reports, tokens and identifiable session records not approved for release. The mixed remaining-project backup is not suitable for unchanged public upload.

Upstream datasets retain their own licenses and attribution requirements. The source-code license does not grant rights to redistribute raw data. Complete per-group license information before setting the Hub license metadata; do not assign a blanket permissive license to mixed third-party material.

Each file or archive needs an immutable revision, size, SHA-256, member root and restore destination. Readers should verify those fields and follow the code repository's data-access guide. This card follows the purpose, provenance, use and limitations structure described in the [Hugging Face dataset-card documentation](https://huggingface.co/docs/hub/datasets-cards).
