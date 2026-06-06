
# Digital Twin Build Plan: SimBench + UKPN + Optimise Prime

## Document purpose

This document is the **full build plan** for a phased digital twin centered on:

- **SimBench** as the solver-ready electrical backbone,
- **Optimise Prime** as the real EV / depot / building-load / flexibility behavior source,
- **UKPN** as the real same-jurisdiction grid context layer.

It is intentionally written from the outside in: first the overview, then the architecture, then the data model, then the algorithms, then the phase-by-phase execution plan, then the failure modes and what cannot yet be planned honestly.

The design target is **not** to overclaim a perfect public-data “true feeder twin.”  
The target is to build the strongest **context-calibrated representative digital twin** that is possible now, and to make the path to a stronger, more literal feeder twin explicit.

## Evidence base used for this plan

This plan is grounded in:

- the uploaded project report, which argues that no single dataset solves all four domains at once: real EV behavior, grid topology/parameters, same-geography localization, and solver-ready representation, and that combinations are structurally necessary;
- the uploaded Optimise Prime guidance PDF, which specifies the released WS1 / WS2 / WS3 table families, especially the WS2 depot, charge-point, EV, telematics, building-load, and flexibility/configuration tables;
- the current official SimBench dataset page;
- the current official UKPN Optimise Prime page;
- the current official UKPN LTDS CIM page;
- the current official pandapower documentation for power flow, diagnostics, time series, and OPF;
- the current official NREL SMART-DS page and DiTTo project page for alternative-grid-backbone comparisons.

Internal source references:
- [Uploaded project report](sandbox:/mnt/data/report.md)
- [Uploaded Optimise Prime guidance PDF](sandbox:/mnt/data/202302_OP_Deliverables_D6_Dataset_Guidance_V4.pdf)

External official references:
- [SimBench datasets page](https://simbench.de/en/download/datasets/)
- [UKPN Optimise Prime page](https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-optimise-prime/)
- [UKPN LTDS CIM page](https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-ltds-cim/)
- [pandapower balanced AC power flow](https://pandapower.readthedocs.io/en/latest/powerflow/ac.html)
- [pandapower time series](https://pandapower.readthedocs.io/en/stable/timeseries.html)
- [pandapower diagnostic](https://pandapower.readthedocs.io/en/latest/powerflow/diagnostic.html)
- [pandapower OPF](https://pandapower.readthedocs.io/en/v3.1.2/opf.html)
- [SMART-DS official overview](https://www.nrel.gov/grid/smart-ds)
- [DiTTo GitHub](https://github.com/NREL/ditto)

Related generated artifacts:
- [Integrated DBML](sandbox:/mnt/data/integrated_data_model.dbml)
- [Integrated SQL DDL](sandbox:/mnt/data/integrated_data_model.sql)
- [Integrated data model spec](sandbox:/mnt/data/integrated_data_model_spec.md)
- [Table/source registry workbook](sandbox:/mnt/data/integrated_table_source_registry.xlsx)
- [Reduced ERD level 0](sandbox:/mnt/data/reduced_erd_l0_context.dbml)
- [Reduced ERD level 1](sandbox:/mnt/data/reduced_erd_l1_core.dbml)
- [Reduced ERD level 2](sandbox:/mnt/data/reduced_erd_l2_integration.dbml)
- [Reduced ERD level 3](sandbox:/mnt/data/reduced_erd_l3_full_index.dbml)

---

# 1. How I will go through this task

This section is deliberately “meta,” because you explicitly asked for a plan of attack **before** the main content and for self-critique at each step.

## 1.1 Task execution plan

### Step A — define the truth target

Before planning anything technical, define what “digital twin” means in this project.

There are three possible meanings:

1. **Benchmark twin**: solver-ready, internally coherent, but not geographically real.
2. **Representative same-geography twin**: real EV behavior and real local grid context attached to a benchmark electrical graph.
3. **True feeder twin**: exact real feeder topology, exact bus placement, exact parameters, exact site-to-node mapping.

For this project, the realistic near-term target is **(2)**, not **(3)**.  
The document must say that clearly up front, because many later design choices only make sense if that target is explicit.

**Self-critique:**  
If this step is skipped, the plan becomes dishonest. The architecture would quietly assume a true feeder twin even though public UKPN + Optimise Prime data does not give exact LV feeder-to-charger truth out of the box. That would make the rest of the plan technically elegant but scientifically overstated.

### Step B — decompose the system into domains

Split the system into domains before talking about tables or models:

- Grid backbone
- EV/depot operations
- UK real-grid context
- Bridge / mapping logic
- Solver and validation layer
- ML/surrogate layer
- API / dashboard / governance layer

**Self-critique:**  
If the architecture is not decomposed into domains, it becomes a giant ingestion diagram with no clear ownership boundaries. That leads to duplicated logic, leaky assumptions, and impossible debugging.

### Step C — inventory data families and what each one is good for

For each source family, write what it contributes and what it cannot contribute.

- SimBench contributes coherent electrical graph + profiles.
- Optimise Prime contributes real EV/depot behavior.
- UKPN contributes same-jurisdiction context and partial grid structure.
- None of them alone solve the whole four-domain problem.

**Self-critique:**  
If the plan does not explicitly separate “what it gives” from “what it does not give,” downstream teams will misuse context as topology, or session data as a nodal network model.

### Step D — decide the canonical build order

The implementation must have an order. The canonical order should be:

1. Ingest source data.
2. Normalize into canonical tables.
3. Build crosswalks / candidate assignments.
4. Construct time-aligned power traces.
5. Allocate to modeled nodes.
6. Run solver.
7. Validate.
8. Export datasets / labels / diagnostics.
9. Add surrogate models later.

**Self-critique:**  
If the build order is not fixed, people will start at the wrong end — for example, training surrogates before the solver truth pipeline is stable, or trying to build final dashboards before the bridge layer exists.

### Step E — choose algorithms per subsystem and compare alternatives

For every subsystem, this document must state:

- chosen default algorithm,
- viable alternatives,
- why the default is chosen now,
- why alternatives are deferred or used only as secondary tools.

That applies to:

- spatial candidate matching,
- time alignment,
- EV session reconstruction,
- background load aggregation,
- bus assignment,
- non-EV load allocation,
- AC PF / OPF / QSTS,
- stress labeling,
- uncertainty and anomaly handling.

**Self-critique:**  
If algorithm choice is left vague, the plan sounds complete while actually leaving the hardest engineering decisions unresolved.

### Step F — include explicit “cannot plan fully yet” items

This document must include a section for things that remain partially unplanned because the data is not public or the exact source semantics are still uncertain.

Examples:

- exact LV feeder topology and line-level depot attachment,
- exact depot geolocation if not released,
- exact `tx_id` crosswalks unless derived from UKPN operational companion datasets,
- some non-public or licensed datasets that Optimise Prime explicitly does not release.

**Self-critique:**  
If this section is omitted, the plan will look stronger than reality and cause false confidence during implementation.

### Step G — define acceptance criteria and kill criteria

Each phase must say:

- what success looks like,
- what “not good enough” looks like,
- what evidence allows moving to the next phase,
- what failure would force a redesign.

**Self-critique:**  
Without acceptance criteria, the project will continue accumulating code while remaining epistemically unvalidated.

---

# 2. Executive summary

The digital twin should be built as a **layered hybrid system**.

At the bottom sits **SimBench**, because it is already solver-ready and can be converted into a clean pandapower network with buses, lines, transformers, loads, generation, and profiles. SimBench is not geographically real, but it is electrically coherent and therefore the best immediate physics engine.

Attached to that sits **Optimise Prime**, primarily **WS2 depot data**, because WS2 contains the most directly relevant operational reality for this project: depots, EVs, charge points, building load, charger telemetry, and trial constraints such as profiled connections and flexibility events.

Wrapped around both sits **UKPN context**, especially LTDS CIM / LTDS tabular / site / smart-meter / transformer-flow data, because UKPN gives real same-jurisdiction structure and demand context. However, the publicly accessible UKPN ecosystem does not automatically provide a complete, open, exact LV feeder-to-charger digital twin. That gap is not a minor nuisance; it is the central modeling challenge.

Therefore, the correct near-term product is a **context-calibrated representative digital twin**, not a literal public-data true feeder twin. The bridge layer must make that explicit. The bridge layer is where depots are assigned to candidate UKPN areas/assets and then mapped onto SimBench surrogate buses/feeder structures for PF.

The build plan should proceed in phases:

- Phase 0: scope and twin-definition freeze
- Phase 1: ingestion and canonicalization
- Phase 2: bridge and mapping layer
- Phase 3: injection construction and baseline calibration
- Phase 4: solver and stress-label truth
- Phase 5: validation
- Phase 6: surrogate modeling and fast screening
- Phase 7: API/dashboard/decision support
- Phase 8: migration / stronger-grid-backbone research

The preferred default solver stack is:

- **pandapower balanced AC power flow** as core truth engine,
- **Newton-Raphson** as default algorithm,
- **BFSW** as secondary radial-feeder robustness option,
- **diagnostic()** before failed runs,
- **run_timeseries()** or controlled time-step loop for scenario simulation,
- **AC OPF** only as secondary repair/oracle layer, not as the first-line workhorse.

The preferred default integration order is:

**Optimise Prime WS2 → UKPN context anchoring → SimBench surrogate placement → pandapower PF/QSTS → stress labels → ML surrogate later**

The strongest current build is not the strongest imaginable build. The strongest imaginable build would add non-public feeder truth or shared-data access and would reduce the bridge layer’s inferential burden. That future route is included, but not assumed.

---

# 3. What “digital twin” means here

## 3.1 Strong definition

A literal digital twin of a feeder would require:

- exact feeder graph,
- exact bus/node set,
- exact transformer locations and ratings,
- exact line parameters,
- exact site-to-bus placement,
- exact time-synchronized injections.

That is the gold standard.

## 3.2 Practical definition for this project

For this project, a “digital twin” should be defined as:

> A solver-backed, time-indexed, scenario-capable model that faithfully represents the electrical response of a **representative local feeder context**, calibrated using real EV/depot behavior and real local grid context, with all inference layers made explicit.

That definition matters because it makes the output scientifically defendable.

It means you are not claiming:
- “this is the exact real feeder behind depot X”

You **are** claiming:
- “this is the best currently defensible, UK-context-calibrated, solver-backed representative model for the feeder conditions relevant to depot X.”

## 3.3 Twin maturity ladder

### Maturity 0 — contextual twin
Real EV/depot behavior is placed against only very coarse grid context. Good for dashboards and planning story. Weak for detailed PF.

### Maturity 1 — benchmark hybrid twin
Real EV/depot behavior is injected into benchmark feeder(s). Honest PF exists, but geography is approximate.

### Maturity 2 — context-calibrated representative twin
Benchmark feeder is selected or parameterized using real UKPN context. This is the best near-term target.

### Maturity 3 — feeder-anchored hybrid twin
A real feeder or near-real feeder structure is partially available, but not fully public / complete.

### Maturity 4 — true feeder twin
Exact feeder topology, parameters, and asset placement are known. This is not the public-data baseline.

The remainder of this document targets **Maturity 2** and prepares for **Maturity 3**.

---

# 4. System overview: the full digital twin in one pass

The full system has seven layers:

1. **Source ingestion layer**
2. **Canonical data layer**
3. **Bridge / crosswalk / assignment layer**
4. **Scenario and injection layer**
5. **Solver and truth-label layer**
6. **ML/surrogate layer**
7. **Serving / dashboard / governance layer**

## 4.1 Mermaid architecture diagram

```mermaid
flowchart LR
  A[SimBench CSV / integrated package] --> B[Canonical grid model]
  C[Optimise Prime WS2 raw tables] --> D[Canonical EV/depot model]
  E[UKPN LTDS / sites / smart meters / transformer flows] --> F[Canonical UKPN context model]

  B --> G[Bridge / crosswalk layer]
  D --> G
  F --> G

  G --> H[Scenario factory]
  H --> I[Time-aligned injection builder]
  I --> J[pandapower PF / QSTS / diagnostics]
  J --> K[Stress metrics + labels]
  K --> L[Exports / datasets / dashboard payloads]
  K --> M[Surrogate training set]
  M --> N[Fast screening model]
  N --> O[Advisory API / dashboard]
```

## 4.2 What each layer does

### Source ingestion layer
This layer acquires downloaded source files and stores them in raw or near-raw form.

### Canonical data layer
This layer turns source-shaped files into stable relational entities and time series.

### Bridge layer
This layer handles everything that is not natively joined.

### Scenario and injection layer
This layer turns depot behavior and baseline demand into per-node per-time solver inputs.

### Solver layer
This layer is the physical truth engine.

### ML layer
This layer accelerates screening once the truth pipeline is stable.

### Serving layer
This layer exposes results and explanations to humans and systems.

---

# 5. Data source roles

## 5.1 SimBench role

SimBench is the **grid backbone**.

It gives:

- buses / nodes,
- lines and transformers,
- loads and generation,
- profiles,
- a clean graph suitable for pandapower-based simulation.

It does not give:

- the true UKPN feeder behind a specific depot,
- native exact same-geography mapping to Optimise Prime sites.

Why keep it anyway? Because a digital twin without a coherent electrical graph is not a usable PF twin. SimBench gives you that coherent graph immediately.

## 5.2 Optimise Prime role

Optimise Prime is the **EV/depot operational reality layer**.

The most important slice is WS2. The guidance document states that WS2 includes:

- depot assets,
- charge point types,
- charge points,
- EV types,
- EVs,
- telematics tables,
- building load measures,
- building catalog,
- charger telemetry,
- profiled connections,
- time-of-use throttling,
- planned flexibility events,
- dispatches,
- summary datasets.

It does not natively give:

- exact public feeder topology behind the depot,
- guaranteed precise public geolocation for every sensitive asset,
- every third-party or commercially confidential dataset used inside the original project.

Its job in the twin is to answer:
- what the EVs wanted,
- what the depot load was,
- what the chargers delivered,
- what operational constraints were active.

## 5.3 UKPN role

UKPN is the **real same-jurisdiction context layer**.

It gives:

- LTDS CIM for structured grid equipment/connectivity down to the lower-voltage busbars of primary substations,
- LTDS tabular electrical/planning metadata,
- primary and secondary site registries,
- transformer data,
- smart-meter feeder/substation aggregate demand,
- transformer operational flow data.

It does not openly guarantee:
- full exact depot-to-LV-bus mapping,
- one-shot solver-ready LV feeder truth down to every charger.

Its job in the twin is to answer:
- what the real local network context looks like,
- what capacities and structures are plausible,
- what aggregated load context exists,
- which real-world feeder/substation families the depot likely belongs to.

## 5.4 Why no single source is enough

This is a structural point, not just a convenience point.

The problem spans four domains:

1. Real EV behavior
2. Grid topology and parameters
3. Same-geography localization
4. Solver-ready electrical representation

SimBench solves mainly (4) and part of (2).  
Optimise Prime solves mainly (1).  
UKPN solves part of (2) and (3).  
No single public source solves all four at the same maturity.

That is why the architecture is **hybrid by design**, not by accident.

---

# 6. Canonical data model

The canonical model should be stored in schemas or namespaces that mirror source families and project-generated layers.

## 6.1 Recommended schema split

- `simbench`: benchmark electrical graph and profiles
- `optimise_prime`: raw and canonical EV/depot entities and telemetry
- `ukpn`: grid context and planning/operational tables
- `integration`: crosswalks, candidate assignments, calibrated aggregate series, node allocations
- `solver`: final injections, scenario specs, run results, diagnostics, stress labels
- `ml`: feature tables, train/validation splits, surrogate predictions, uncertainty outputs
- `app`: dashboard/API payloads and cached summaries

## 6.2 Why a canonical model matters

Without a canonical model, every algorithm ends up reading source files directly. That leads to:

- repeated parsing logic,
- inconsistent timestamp alignment,
- different meanings for the same site/vehicle/transformer across modules,
- brittle joins,
- irreproducible experiments.

The canonical layer is the contract that makes the system debuggable.

## 6.3 Minimal canonical entities

### SimBench entities
- substation
- node/bus
- line
- transformer
- load
- generation
- storage
- profiles
- scenario metadata

### Optimise Prime entities
- depot
- charge point type
- charge point
- socket
- EV type
- vehicle
- building site
- building device
- building load measurement
- CP measurement
- profiled-connection interval
- TOU interval
- flexibility plan/interval/dispatch

### UKPN entities
- grid/primary site
- secondary site
- transformer
- LTDS circuit
- LTDS transformer 2W/3W
- true peak demand
- fault level
- smart-meter feeder/substation HH demand
- transformer HH flow
- optional LTDS CIM ingested object sets

### Integration entities
- depot candidate assignment
- secondary-to-SimBench-substation mapping
- depot-to-SimBench-node assignment
- socket-to-node assignment
- non-EV load allocation
- depot background load timeseries
- depot EV load timeseries
- headroom timeseries
- solver injection timeseries

---

# 7. Full implementation phases

This is the core build plan.

Each phase includes:
- objective,
- inputs,
- outputs,
- algorithms,
- self-critique.

## Phase 0 — scope freeze and twin-definition freeze

### Objective
Freeze what kind of twin is being built and what claims are allowed.

### Inputs
- research conclusions,
- current data access reality,
- target use cases.

### Outputs
- one-page twin-definition memo,
- allowed claims list,
- prohibited overclaims list,
- target maturity level = Maturity 2.

### Mandatory decisions
- exact public-data true feeder twin is **not** assumed;
- SimBench remains the immediate physics backbone;
- WS2 is the primary Optimise Prime workstream;
- UKPN is context and partial structure, not blindly assumed full feeder truth.

### Algorithms
No numerical algorithms here. This is a modeling-governance phase.

### Self-critique
If Phase 0 is skipped, all later engineering work can still be correct in code but wrong in scientific claims.

---

## Phase 1 — source acquisition and raw ingestion

### Objective
Acquire and stage all required source files in reproducible raw zones.

### Inputs
- SimBench chosen network packages,
- Optimise Prime public blobs/files,
- UKPN portal datasets,
- ETL configuration.

### Outputs
- immutable raw ingestion buckets,
- checksums,
- data manifests,
- ingestion logs,
- schema snapshots.

### Detailed steps

#### 1.1 SimBench acquisition
Choose the specific SimBench grids that match the project’s target voltage and topology style. At minimum, you should decide whether you are using an MVLV mixed or urban case, and whether switch representation is in `sw` or `no_sw` form.

#### 1.2 Optimise Prime acquisition
Acquire the WS2 files through the official blob-access route. Retain the guidance PDF and any FAQ/metadata artifacts alongside the data.

#### 1.3 UKPN acquisition
Acquire:
- LTDS tabular tables,
- site datasets,
- smart-meter feeder/substation tables,
- transformer flow tables,
- LTDS CIM if granted / accessible.

#### 1.4 Raw storage pattern
Store raw files using a deterministic layout such as:

```text
/raw/
  /simbench/{dataset_code}/...
  /optimise_prime/ws1/...
  /optimise_prime/ws2/...
  /optimise_prime/ws3/...
  /ukpn/{dataset_name}/{date_snapshot}/...
```

#### 1.5 Metadata capture
Capture:
- download timestamp,
- file checksum,
- source URL,
- portal metadata,
- access mode,
- schema version if known.

### Algorithms
- checksum hashing for file integrity,
- schema fingerprinting,
- source manifest generation.

### Alternatives considered
- manual ad hoc downloads into a notebook folder,
- direct “read from portal every run” ingestion.

### Chosen default
Immutable raw snapshots with manifests.

### Why
The twin must be reproducible. If source files change silently, your solver results become non-auditable.

### Self-critique
This phase sounds simple, but it is where many research systems already fail. If raw snapshotting is not strict, later debugging becomes impossible.

---

## Phase 2 — canonicalization and semantic normalization

### Objective
Turn source-shaped data into stable tables with stable semantics.

### Inputs
- raw source files,
- source guidance documents,
- current ERD and schema registry.

### Outputs
- canonical schemas,
- unit-normalized columns,
- timestamp-normalized tables,
- entity dimensions and time-series facts.

### Detailed steps

#### 2.1 SimBench normalization
Convert SimBench CSVs or direct package loads into canonical grid tables. Ensure every node, line, transformer, load, and profile is expressed in the units expected by pandapower and your internal analytics layer.

#### 2.2 Optimise Prime normalization
Explode event-style or CDC-like source tables into stable entities and measurement facts. For example:

- `depots` → current `depot` table
- `chargepoints` → current `chargepoint` table
- `nortech_ihost_measurements` → typed CP measurement fact table
- `profiled_connections` → interval constraints
- `planned_flexibility_events` → normalized plan + interval tables

#### 2.3 UKPN normalization
Normalize site IDs, feeder IDs, transformer IDs, timestamps, voltage units, power units, and table semantics. Treat portal sample tables differently from full-history tables if access modes differ.

#### 2.4 Unit normalization
Standardize:
- kW / MW,
- kWh / MWh,
- kvar / Mvar,
- timestamps to UTC,
- HH intervals vs 1-minute intervals vs hourly intervals.

### Algorithms
- JSON flattening / event normalization,
- schema conformance checks,
- unit conversion functions,
- timestamp standardization and timezone normalization.

### Alternatives considered
- leave each source in source-native shape and convert inside each analytic notebook,
- partially normalize only the “used now” tables.

### Chosen default
Full canonicalization for all directly relevant Phase-1 tables.

### Why
Without canonicalization, the bridge and solver layers become unmaintainable.

### Self-critique
Over-normalization is also a risk. If canonicalization becomes too abstract too early, you may lose source nuance. Keep raw lineage columns so that every canonical row can be traced back.

---

## Phase 3 — bridge layer and asset anchoring

### Objective
Create the explicit mapping layer between Optimise Prime, UKPN, and SimBench.

### Inputs
- canonical source schemas,
- depot/site identifiers,
- UKPN site/feeder/substation context,
- SimBench substation/node candidates.

### Outputs
- depot candidate assignments,
- UKPN-to-SimBench mappings,
- node allocation tables,
- confidence scores,
- review queues for unresolved assignments.

### This is the hardest phase.

Because source families do not natively line up, the bridge layer is where the twin becomes honest or dishonest.

### Detailed steps

#### 3.1 Depot-to-UKPN candidate anchoring
For each WS2 depot, generate candidate UKPN anchors using:
- DNO region,
- site/power meter identifiers,
- postcode or area tags if available,
- connection capacity,
- nearest plausible site/substation,
- transformer headroom plausibility,
- temporal consistency with local load context.

#### 3.2 UKPN-to-SimBench surrogate mapping
For each chosen UKPN context anchor, select the best SimBench feeder/substation surrogate using:
- voltage level,
- feeder class,
- capacity class,
- urban / semi-urban / rural type,
- aggregate demand shape resemblance,
- transformer count and size resemblance,
- EV hosting plausibility.

#### 3.3 Depot-to-node placement
Assign the depot to a modeled node or set of nodes on the chosen SimBench surrogate.

#### 3.4 Socket-to-node placement
Optionally assign sockets/chargers below the depot-level node when per-socket electrical placement is needed.

#### 3.5 Non-EV baseline allocation
Use UKPN aggregate feeder or substation demand to calibrate or distribute non-EV baseline load across the surrogate graph.

### Algorithms

#### Candidate anchoring algorithms
1. **Deterministic rule-based matching**
   - exact / semi-exact string matching on known identifiers,
   - DNO region filtering,
   - power meter / site linkage,
   - voltage/capacity plausibility filters.

2. **Scored candidate ranking**
   - weighted score over geography, capacity, topology class, and demand context.

3. **Bipartite assignment / Hungarian algorithm**
   - useful if multiple depots compete for a limited number of UKPN candidate assets and you want one-to-one assignment under a score matrix.

4. **Probabilistic record linkage**
   - if names, identifiers, and location clues are fuzzy.

#### Recommended default
- start with **rule-based candidate generation**,
- then **weighted scoring**,
- then optionally **Hungarian assignment** if global consistency matters.

#### Why not start with graph neural or complex ML matching?
Because the matching target itself is not fully labeled. You should not use a learned matcher before you have a human-audited gold set.

#### SimBench surrogate selection algorithms
1. **Rule-based archetype selection**
2. **Nearest-neighbor selection on feeder summary features**
3. **Clustering + medoid feeder selection**
4. **Optimization-based synthetic parameter fitting**

#### Recommended default
- begin with **rule-based archetype selection**,
- upgrade to **nearest-neighbor on feeder summary features**,
- leave optimization-based fitting for later.

### Self-critique
This is the phase most likely to fail silently. It is easy to build a lot of mapping logic that “looks reasonable” but has never been audited. Every bridge table needs:
- confidence score,
- mapping method,
- provenance,
- manual review status.

---

## Phase 4 — time alignment and injection construction

### Objective
Construct the time-indexed power injections that the solver will use.

### Inputs
- depot building load,
- EV charging telemetry,
- configuration constraints,
- UKPN aggregate demand context,
- node assignments,
- scenario definitions.

### Outputs
- depot background load time series,
- depot EV load time series,
- feeder/non-EV baseline time series,
- final nodal P/Q injection matrices.

### Detailed steps

#### 4.1 Choose master time base
The clean default is **30-minute** time steps for the integrated context layer because:
- UKPN feeder/substation smart-meter data is half-hourly,
- flexibility schedules frequently align well at 30-minute granularity,
- it reduces computational volume.

But preserve 1-minute source data for:
- charger dynamics,
- building-load fidelity,
- advanced studies,
- future sub-hourly sensitivity runs.

#### 4.2 Build depot background load
Aggregate building load devices by `site_id` / depot and resample onto the master grid. Use power factor where available to derive Q.

#### 4.3 Build depot EV load
Aggregate charger measurements by depot, socket, charger, vehicle, and time. Respect the effect of profiled connections, TOU throttling, and flexibility dispatches.

#### 4.4 Reconstruct EV traces where needed
If a time series is incomplete, reconstruct charging traces from:
- charger telemetry,
- session boundaries,
- energy delivered,
- charger rating,
- EV type charge limits,
- operational constraint intervals.

#### 4.5 Build non-EV feeder baseline
Use UKPN aggregate feeder/substation demand as calibration context. Remove or separately account for the Optimise Prime depot contribution if double counting is possible.

#### 4.6 Allocate to nodes
Push background and EV injections into the selected SimBench buses according to the bridge layer and allocation rules.

#### 4.7 Construct final P/Q injection matrix
This is the solver-ready time-indexed table, typically:
- scenario_id,
- time,
- bus/node,
- P,
- Q,
- provenance flags.

### Algorithms

#### Time alignment algorithms
1. **Nearest-neighbor alignment**
2. **Forward fill**
3. **Backward fill**
4. **Interval overlap allocation**
5. **Energy-preserving resampling**
6. **Spline interpolation** (mostly avoid for operational power traces)
7. **Step-hold reconstruction**

#### Recommended default
- **energy-preserving resampling** for power/energy series,
- **step-hold** for configuration constraints,
- **interval overlap allocation** for dispatch and flexibility events,
- avoid smooth interpolation for charger power because it invents non-physical ramps.

#### Q derivation algorithms
1. **Use measured power factor**
2. **Infer from charger/building class with fixed PF**
3. **Assume near-unity PF for EV charging**
4. **Estimate via regression if enough data exists**

#### Recommended default
- use measured PF where available,
- otherwise assume near-unity PF for EV charging and measured/estimated PF for background building load,
- keep provenance flags for inferred Q.

#### Baseline allocation algorithms
1. **Uniform allocation**
2. **Load-class weighted allocation**
3. **Transformer-capacity weighted allocation**
4. **Historical-demand weighted allocation**
5. **Optimization-based allocation**

#### Recommended default
- start with **transformer-capacity + demand-weighted allocation**,
- avoid uniform allocation except for sanity tests.

### Self-critique
This phase is where temporal and spatial mistakes combine. If either alignment or allocation is wrong, the solver will still run, but the result will be physically misleading. Every allocation rule should therefore be versioned and sensitivity-tested.

---

## Phase 5 — solver and physics truth generation

### Objective
Run the electrical truth engine on the integrated injections.

### Inputs
- SimBench-based pandapower network,
- nodal P/Q injections,
- transformer and line constraints,
- scenario metadata.

### Outputs
- per-step PF results,
- convergence flags,
- voltages,
- line loading,
- transformer loading,
- scenario-level stress metrics.

## 5.1 Solver stack

### Default solver
**pandapower balanced AC power flow**

### Default algorithm
**Newton-Raphson (`nr`)**

Why:
- robust default,
- strong community use,
- already aligned with current project direction,
- well supported in pandapower documentation.

### Secondary algorithm
**Backward/Forward Sweep (`bfsw`)**

Why:
- especially suited for radial and weakly meshed networks,
- good fallback for distribution-style feeders,
- useful when NR struggles or when feeder structure is strongly radial.

### Additional options worth knowing
- `iwamoto_nr`: more robust than plain NR in some difficult cases, but slower.
- `gs`: Gauss-Seidel; usually too weak / slow for the core workflow.
- `fdbx`, `fdxb`: fast-decoupled; usually not the first choice for the detailed distribution problem.
- `runpp_pgm`: power-grid-model-backed run for performance experiments; useful later.
- `runpp_3ph`: three-phase asymmetric PF if later work needs phase realism.
- `rundcpp`: fast DC PF for rough screening, not truth for LV distribution.
- AC OPF and DC OPF: better positioned as secondary repair/oracle tools.

## 5.2 Why AC PF is the truth engine

The report is already clear on this point: the key operational questions are nonlinear because voltage drops, line loading, transformer loading, and interactions between injections all matter. That makes AC PF the correct truth simulator for Phase 1 and Phase 2 offline screening.

## 5.3 Detailed solver procedure

### 5.3.1 Pre-solve diagnostics
Run network diagnostic checks before scenario batches:
- disconnected elements,
- missing ext_grid,
- zero-impedance lines,
- inconsistent voltages,
- switch configuration problems,
- overloaded or malformed networks.

### 5.3.2 Base-case solve
Run PF on baseline network with non-EV demand only.

### 5.3.3 EV-injected solve
Run PF after adding EV/depot injections.

### 5.3.4 Constraint extraction
Extract:
- minimum voltage,
- maximum line loading,
- maximum transformer loading,
- convergence flags,
- per-element stress details.

### 5.3.5 Optional repair solve
If desired, run secondary optimization or repair logic.

## 5.4 Algorithm study for solver choices

### Option A — AC PF with Newton-Raphson
**Pros:** best default balance of robustness and fidelity  
**Cons:** can still fail on ugly or poorly conditioned networks

### Option B — BFSW
**Pros:** better aligned with radial distribution feeders  
**Cons:** less universal, less flexible for future meshed or more complex configurations

### Option C — AC OPF
**Pros:** can produce repair/optimal redispatch suggestions  
**Cons:** heavier, slower, more failure modes, not ideal as first-line truth engine

### Option D — DC PF / DC OPF
**Pros:** fast  
**Cons:** not adequate as truth for LV voltage-drop and reactive effects

### Option E — power-grid-model backend
**Pros:** potentially faster C++ core  
**Cons:** conversion limitations, extra compatibility constraints

### Recommended policy
- `nr` is the primary truth engine,
- `bfsw` is the first fallback,
- diagnostic runs precede retries,
- AC OPF is reserved for repair/oracle studies,
- DC approximations are allowed only for prefiltering or explanatory comparison, not final truth.

### Self-critique
This is the safest current choice, but it is not automatically the fastest or most future-proof. If performance becomes a bottleneck, the solver strategy must be revisited after correctness is demonstrated.

---

## Phase 6 — stress metrics, labels, and dataset export

### Objective
Turn raw PF outputs into research-ready and operator-ready outputs.

### Inputs
- per-step PF results,
- operational thresholds,
- scenario metadata.

### Outputs
- stress metrics,
- margin labels,
- ML training datasets,
- dashboard payloads,
- per-element diagnostics.

### Detailed steps

#### 6.1 Define stress metrics
At minimum:
- voltage minima,
- voltage violation count,
- line max loading,
- transformer max loading,
- convergence status.

#### 6.2 Define margin metrics
How close each scenario is to:
- voltage lower bound,
- line thermal limit,
- transformer thermal limit.

#### 6.3 Define stress score
Build a composite or multi-head label that preserves interpretability.

#### 6.4 Export multiple views
- raw stepwise outputs,
- scenario summary table,
- per-element stress table,
- ML feature/label table,
- dashboard summary.

### Algorithms

#### Label construction options
1. **Binary feasible/infeasible**
2. **Margin-based regression targets**
3. **Ordinal severity bins**
4. **Continuous stress score**
5. **Multi-task labels (voltage, line, transformer, convergence separately)**

#### Recommended default
Use **multi-task labels plus a continuous composite stress score**.

Why:
- binary labels are too blunt,
- continuous metrics preserve learning signal,
- multi-task labels retain interpretability.

### Self-critique
A single stress score can hide different failure modes. Keep both the composite and its decomposed components.

---

## Phase 7 — validation and credibility

### Objective
Prove that the twin is useful, stable, and honest.

### Inputs
- raw source data,
- solver outputs,
- scenario definitions,
- mapping tables.

### Outputs
- validation report,
- calibration report,
- sensitivity analysis,
- known-limitation statement.

### Validation categories

#### 7.1 Data validation
- schema checks,
- null/duplicate checks,
- range checks,
- identifier consistency.

#### 7.2 Mapping validation
- manual review of depot candidate assignments,
- confidence thresholding,
- exception queue.

#### 7.3 Time-series validation
- energy consistency between raw and resampled series,
- no phantom power,
- no negative impossible values unless physically justified.

#### 7.4 Physical validation
- sanity of base-case voltages,
- loading plausibility,
- no pathological zero-impedance artifacts,
- reasonable response to added EV load.

#### 7.5 Context calibration validation
- feeder/substation totals align broadly with UKPN aggregates,
- depot building + EV totals align with expected site constraints.

#### 7.6 Sensitivity validation
Run multiple allocation and mapping policies and quantify effect size.

### Algorithms
- backtesting against aggregate totals,
- Monte Carlo / parameter sweep on uncertain allocations,
- scenario-based sensitivity testing,
- ablation of different mapping rules.

### Self-critique
Validation cannot prove an exact feeder twin if the source data never provided one. The best it can prove is that the representative twin is internally coherent, calibration-aware, and uncertainty-labeled.

---

## Phase 8 — surrogate modeling and fast screening

### Objective
Train a fast approximation model once solver truth is reliable.

### Inputs
- engineered feature sets,
- stress labels,
- scenario metadata,
- uncertainty / provenance flags.

### Outputs
- trained surrogate,
- calibration curves,
- OOD detector,
- fallback policy.

### Recommended modeling strategy

#### Stage 1
Use simple baseline models:
- gradient boosted trees,
- random forests,
- elastic net for selected margin tasks.

#### Stage 2
Upgrade to richer models:
- temporal CNN / TCN,
- transformer-style sequence models,
- graph-aware models if node-level features are dense enough.

#### Stage 3
Add safety:
- uncertainty estimation,
- OOD detection,
- selective abstention,
- solver fallback triggers.

### Why not start with deep models?
Because if the truth layer is unstable, the deep model will only learn your engineering mistakes faster.

### Self-critique
This phase should not start until the bridge layer and solver layer are demonstrably stable. Otherwise the surrogate will encode dataset noise and false alignments as if they were reality.

---

# 8. Full algorithm catalog and option study

This section is deliberately long, because you asked for all algorithms that will be used and a study between options.

## 8.1 Ingestion and schema algorithms

### Used
- checksum hashing
- schema fingerprinting
- deterministic raw manifest generation

### Alternatives
- manual download tracking
- ad hoc notebook imports

### Chosen
Deterministic raw manifesting because provenance is non-negotiable.

---

## 8.2 Canonicalization algorithms

### Used
- JSON flattening
- CDC/event-log collapse into current-state dimensions
- timestamp normalization
- unit harmonization

### Alternatives
- source-native reads everywhere
- partial normalization only

### Chosen
Full canonicalization for directly used tables, because bridge logic and solver inputs depend on stable semantics.

---

## 8.3 Depot-to-UKPN matching algorithms

### Option 1 — exact deterministic join
Use exact IDs such as `PowerMeterId`, site IDs, or direct published identifiers.

**Best when:** IDs line up exactly  
**Weakness:** often unavailable across source families

### Option 2 — rules + weighted scoring
Use DNO region, capacity, site labels, postcode/area, and demand plausibility.

**Best when:** clues exist but no exact hard key exists  
**Weakness:** score tuning can be subjective

### Option 3 — Hungarian assignment
Solve a one-to-one or constrained assignment over score matrices.

**Best when:** multiple depots / multiple candidate assets must be assigned coherently  
**Weakness:** still depends on the quality of the score matrix

### Option 4 — probabilistic linkage
Use probabilistic matching over fuzzy string/location/capacity features.

**Best when:** data is messy and partially ambiguous  
**Weakness:** harder to explain operationally

### Recommended sequence
Exact deterministic → rule-based candidates → weighted scoring → Hungarian assignment if needed → manual audit.

---

## 8.4 UKPN-to-SimBench surrogate selection algorithms

### Option 1 — static archetype rules
Match by voltage tier, urban class, capacity class.

### Option 2 — nearest-neighbor on feeder summary vector
Construct feature vectors from feeder/site summaries and match to the closest SimBench case.

### Option 3 — clustering + medoid selection
Cluster UKPN-like contexts and assign each cluster a standard SimBench surrogate.

### Option 4 — optimization-based synthetic fitting
Tune parameters of a synthetic backbone to match target statistics.

### Recommended sequence
Start with static rules, then move to nearest-neighbor, then optionally to fitted synthetic optimization once enough data exists.

---

## 8.5 EV session-to-power reconstruction algorithms

### Option 1 — direct use of measured charger telemetry
Use `realpower`, `currentlimit`, `totalenergy`, and statuses.

**Best when:** CP measurements are present  
**Default for WS2:** yes

### Option 2 — session reconstruction from start/end/energy
Build piecewise constant or piecewise bounded traces.

**Best when:** only session summaries exist  
**Weakness:** less faithful intra-session dynamics

### Option 3 — EV-model-constrained charging simulation
Use EV type, charger type, battery size, and arrival/departure windows.

**Best when:** wanting more realistic charging physics from sparse session data  
**Weakness:** model assumptions matter

### Recommended default
For WS2, use direct charger telemetry first. Fall back to session reconstruction only when telemetry is missing.

---

## 8.6 Building-load aggregation algorithms

### Option 1 — sum all devices directly
Simplest if all devices under a site are wanted.

### Option 2 — device-category filtering
Use only “mains” or top-level categories from the building catalog.

### Option 3 — panel/zone-aware aggregation
Preserve electrical substructure in the depot.

### Recommended default
Start with **site-total aggregation** validated against the depot’s `PowerMeterId` logic, then optionally preserve category-level decomposition later.

---

## 8.7 P/Q estimation algorithms

### Option 1 — use measured PF
Best if available.

### Option 2 — compute Q from P and PF
If P and PF are known, derive Q.

### Option 3 — fixed PF assumptions by asset class
Useful when only P is known.

### Option 4 — learned PF estimator
Only justified after substantial labeled history exists.

### Recommended default
Measured PF first; otherwise fixed class-based assumptions with provenance tags.

---

## 8.8 Non-EV baseline allocation algorithms

### Option 1 — uniform node allocation
Fast, weak.

### Option 2 — transformer-capacity weighting
Better physical prior.

### Option 3 — demand-shape-weighted allocation
Use known load mix or feeder/substation shape similarities.

### Option 4 — optimization fit to UKPN aggregate constraints
Best long-term option.

### Recommended default
Transformer-capacity + demand-shape weighting, sensitivity tested against a simple uniform baseline.

---

## 8.9 Power-flow / simulation algorithms

### Option 1 — Newton-Raphson AC PF
Default truth engine.

### Option 2 — Iwamoto NR
Robustness option.

### Option 3 — BFSW
Radial distribution fallback.

### Option 4 — DC PF
Only for coarse screening.

### Option 5 — runpp_pgm
Performance option later.

### Option 6 — 3-phase PF
Needed only when phase asymmetry becomes a core research question.

### Option 7 — AC OPF
Repair/oracle.

### Option 8 — DC OPF
Coarse optimization only.

### Recommended policy
NR primary, BFSW fallback, diagnostic before retries, OPF deferred to repair.

---

## 8.10 Stress scoring algorithms

### Option 1 — hard-threshold binary label
Too coarse.

### Option 2 — margin regression only
Good but less operator-readable by itself.

### Option 3 — severity classes only
Readable but lossy.

### Option 4 — multi-head + composite score
Best trade-off.

### Recommended default
Multi-head metrics with composite score.

---

## 8.11 Uncertainty / OOD algorithms

### Option 1 — simple confidence heuristics from mapping quality
Useful immediately.

### Option 2 — ensemble uncertainty
Good mid-term.

### Option 3 — conformal prediction
Strong for distribution-free calibration.

### Option 4 — distance-based OOD on scenario space
Useful early.

### Recommended default
Start with rule-based provenance/confidence + distance-based OOD, then add ensemble or conformal later.

---

# 9. Detailed phase-by-phase build instructions

This section is deliberately more operational than the earlier phases.

## 9.1 Build order for code repositories

A good repository split is:

```text
/twin/
  /configs
  /raw_ingest
  /canonical_models
  /bridge
  /scenario_factory
  /solver
  /validation
  /ml
  /api
  /docs
```

### Why
Because the main architectural failure mode in this kind of project is mixing ingestion, bridge logic, solver logic, and dashboard code into one notebook folder.

## 9.2 Raw ingestion implementation order

1. Build source manifests.
2. Download and store raw snapshots.
3. Validate checksums.
4. Record schema fingerprints.
5. Register source versions in a metadata table.

## 9.3 Canonical layer implementation order

### SimBench first
Because it gives the stable solver graph.

### Optimise Prime second
Because it gives the real demand side.

### UKPN third
Because it enriches and calibrates but is not the first blocker for getting PF to run.

## 9.4 Bridge layer implementation order

1. Depot → UKPN candidate matching
2. UKPN → SimBench surrogate selection
3. Depot → SimBench node assignment
4. Non-EV baseline distribution
5. Provenance/confidence registry

## 9.5 Scenario factory implementation order

1. Define master timeline
2. Build baseline-only scenario
3. Add EV demand
4. Add constraint-activated scenarios
5. Add sensitivity variants
6. Add stochastic seed support

## 9.6 Solver implementation order

1. Load SimBench network
2. Inject baseline-only series
3. Validate base-case PF
4. Inject EV series
5. Validate incremental impact
6. Add batch simulation over many scenarios
7. Export results

## 9.7 Validation implementation order

1. Schema validation
2. Data sanity checks
3. Mapping audits
4. Physical sanity checks
5. Aggregate calibration checks
6. Sensitivity analysis
7. Final known-limits memo

---

# 10. System architecture in deployment form

## 10.1 Logical architecture

```mermaid
flowchart TB
  subgraph Sources
    S1[SimBench]
    S2[Optimise Prime]
    S3[UKPN]
  end

  subgraph Storage
    R[Raw lake]
    C[Canonical warehouse]
    B[Bridge tables]
    V[Validation store]
  end

  subgraph Compute
    F[Scenario factory]
    I[Injection builder]
    P[pandapower solver]
    L[Label builder]
    M[ML training]
  end

  subgraph Serving
    A[API]
    D[Dashboard]
    X[Experiment tracker]
  end

  S1 --> R
  S2 --> R
  S3 --> R

  R --> C
  C --> B
  B --> F
  F --> I
  I --> P
  P --> L
  L --> M
  L --> A
  L --> D
  P --> X
  M --> X
```

## 10.2 Physical deployment recommendation

### Dev environment
- local Python environment,
- containerized ETL,
- object-store or filesystem raw lake,
- PostgreSQL or DuckDB/Parquet for analytics,
- notebook environment for exploration.

### Research/staging environment
- scheduled ETL,
- database-backed canonical store,
- batch solver workers,
- ML experiment tracking,
- dashboard service.

### Production-like environment
Only after bridge and solver quality are stable:
- API wrapper,
- cached scenario results,
- explicit uncertainty and fallback to solver,
- audit logging.

---

# 11. Validation matrix and acceptance criteria

## 11.1 Phase 1 acceptance
- all source files ingested,
- checksums stored,
- schemas fingerprinted,
- no undocumented file drift.

## 11.2 Phase 2 acceptance
- canonical tables match source semantics,
- timestamps normalized,
- no unresolved unit mismatches in used fields.

## 11.3 Phase 3 acceptance
- every active WS2 depot has at least one candidate UKPN anchor,
- every used depot has a reviewed bridge status,
- confidence scores exist,
- unmatched depots are explicitly flagged, not silently dropped.

## 11.4 Phase 4 acceptance
- final injection tables can be generated reproducibly,
- energy accounting holds under resampling,
- no silent double counting.

## 11.5 Phase 5 acceptance
- base-case PF converges on the chosen SimBench cases,
- EV scenarios converge at acceptable rate,
- failures are diagnosable, not mysterious.

## 11.6 Phase 6 acceptance
- labels are versioned,
- multi-head metrics and composite stress score exported,
- stress score is auditable.

## 11.7 Phase 7 acceptance
- calibration and sensitivity reports exist,
- known limitations are written explicitly.

## 11.8 Phase 8 acceptance
- surrogate beats simple baselines,
- OOD and fallback policy implemented,
- surrogate is never used where solver confidence is required and model confidence is low.

---

# 12. Risk register

## 12.1 Highest-risk technical risks

### Risk: wrong depot anchoring
If a depot is attached to the wrong UKPN context, the rest of the pipeline can still work but will tell the wrong electrical story.

**Mitigation:** confidence scoring, candidate review, sensitivity tests.

### Risk: double counting load
If UKPN aggregate demand already includes the depot load and you also inject depot load separately, you inflate feeder demand.

**Mitigation:** explicit baseline/depot separation logic and calibration checks.

### Risk: false nodal precision
If aggregate context is allocated too aggressively to nodes, the results may look more precise than they really are.

**Mitigation:** provenance flags, confidence bands, honest reporting language.

### Risk: overuse of OPF
Using OPF too early can consume time and create convergence headaches before the basic twin is stable.

**Mitigation:** keep AC PF as core truth engine; use OPF later.

### Risk: surrogate rush
Training ML before the bridge and solver are stable will lock in errors.

**Mitigation:** delay surrogate phase until validation passes.

## 12.2 Data-access risks

### Risk: portal schema drift
Source files or portal metadata may change.

**Mitigation:** raw snapshotting, schema fingerprints.

### Risk: missing shared data
Exact feeder truth may remain unavailable.

**Mitigation:** design for representative-feeder mode as the default, not as a failed fallback.

### Risk: credential rotation
Optimise Prime SAS or UKPN portal access methods may change.

**Mitigation:** stable landing-page links in metadata, not hardcoded secrets in code.

---

# 13. What cannot be fully planned today

You explicitly asked that this be stated.

## 13.1 Exact feeder-to-charger topology

This cannot be fully planned from the public source set alone because the public source set does not expose a guaranteed exact LV feeder path from every depot charger to an exact electrical bus.

That is not a planning failure. It is a source-data limitation.

## 13.2 Exact depot geolocation and non-public third-party data

The public Optimise Prime release explicitly excludes certain precise locations, capacities, and licensed third-party datasets. Therefore, any plan that assumes exact spatial truth for every sensitive asset would be overclaiming.

## 13.3 Guaranteed one-to-one `tx_id` semantics

Operational transformer IDs may need crosswalk logic or companion datasets. The plan accounts for that, but the exact engineering depends on source behavior at implementation time.

## 13.4 Fully phase-resolved LV studies

The current plan is balanced AC PF first. If exact phase connectivity or severe phase imbalance becomes central, the architecture can evolve to 3-phase studies, but that is not the Phase-1 assumption.

## 13.5 Policy/context limitations

### ChatGPT policy limitation
No material project-planning section was blocked by policy. There is no policy reason preventing a technical plan here.

### Context-window limitation
The context window was **not** the active blocker for this plan. The real blockers are data availability and source ambiguity, not token budget.

### Honest limitation
The main limitations are **external and epistemic**, not conversational:
- some required feeder truth is not public,
- some table semantics must be verified after live acquisition,
- some exact crosswalks are engineering tasks, not static facts.

---

# 14. Comparative study of alternative build routes

## 14.1 Route A — SimBench + Optimise Prime + UKPN context (recommended)

### What it is
Keep SimBench as the graph, add Optimise Prime as real EV/depot load, use UKPN for context and calibration.

### Strengths
- strongest immediate path,
- compatible with current pandapower-centered approach,
- honest representative-feeder PF,
- fastest way to a functioning digital twin.

### Weaknesses
- not a literal true feeder twin,
- bridge layer must do real work.

### Verdict
**Recommended near-term route**

---

## 14.2 Route B — UKPN + Optimise Prime without SimBench

### What it is
Try to build the full twin directly from UKPN + Optimise Prime only.

### Strengths
- strongest same-jurisdiction story,
- least dependence on benchmark data.

### Weaknesses
- highest risk of incomplete public graph,
- heavy burden on missing topology/placement,
- larger engineering uncertainty.

### Verdict
**Good medium-term research route, not best immediate production of a working twin**

---

## 14.3 Route C — SMART-DS + Optimise Prime

### What it is
Swap SimBench for SMART-DS or another large synthetic backbone.

### Strengths
- stronger synthetic grid realism than many small benchmarks,
- rich scenario capabilities,
- useful for long-term research.

### Weaknesses
- OpenDSS-centered ecosystem,
- migration and conversion burden,
- weaker same-geography narrative than UKPN context,
- not a drop-in replacement for current pandapower workflow.

### Verdict
**Strong future candidate, not first build route**

---

## 14.4 Route D — Swiss-PDGs + EV data

### What it is
Use a different synthetic or semi-synthetic feeder family as the graph.

### Strengths
- potentially strong synthetic distribution realism,
- useful for grid-focused experiments.

### Weaknesses
- same-jurisdiction mismatch,
- integration burden,
- weaker connection to the UK deployment story.

### Verdict
**Research comparison route, not the primary digital twin route**

---

## 14.5 Why Route A wins now

Route A wins because it minimizes the number of unsolved hard problems at once.

It says:
- keep the strongest existing solver graph,
- import the strongest real EV/depot behavior,
- use the strongest available UK same-jurisdiction context,
- make the bridge assumptions explicit.

That is the best engineering trade-off.

---

# 15. Deliverables by phase

## Phase 0 deliverables
- twin-definition memo
- claims register
- source access register

## Phase 1 deliverables
- raw manifests
- ingestion scripts
- schema snapshots

## Phase 2 deliverables
- canonical SQL schema
- parsed source tables
- unit normalization library

## Phase 3 deliverables
- candidate assignment tables
- bridge score functions
- mapping audit report

## Phase 4 deliverables
- scenario config files
- injection builder
- nodal P/Q time series

## Phase 5 deliverables
- pandapower runner
- convergence logs
- per-scenario PF outputs
- stress labels

## Phase 6 deliverables
- validation report
- sensitivity study
- uncertainty notes

## Phase 7 deliverables
- ML training datasets
- surrogate baselines
- fallback policy

## Phase 8 deliverables
- dashboard/API
- experiment tracker
- operational playbook

---

# 16. Concrete next actions

If this project started tomorrow, the first ten actions should be:

1. Freeze the twin definition as “context-calibrated representative twin.”
2. Choose the initial SimBench feeder family.
3. Acquire and snapshot WS2 Optimise Prime data.
4. Acquire and snapshot current UKPN open datasets.
5. Stand up raw manifests and checksum tracking.
6. Build canonical `depot`, `chargepoint`, `vehicle`, `building_load_measurement`, and `cp_measurement` tables.
7. Build canonical UKPN site / transformer / feeder HH context tables.
8. Implement depot-to-UKPN candidate scoring.
9. Implement UKPN-to-SimBench surrogate selection.
10. Build and validate the first nodal injection matrix and run PF.

That is the shortest path to a working, defensible first twin.

---

# 17. Final recommendation

Build the twin in this exact order:

1. **Keep SimBench as the electrical backbone**
2. **Use Optimise Prime WS2 as the real operational behavior layer**
3. **Use UKPN as real same-jurisdiction context**
4. **Make the bridge layer explicit and versioned**
5. **Use AC PF as the truth engine**
6. **Delay OPF and ML until the truth pipeline is stable**
7. **Validate aggressively**
8. **Report honestly as a representative, context-calibrated digital twin unless and until stronger feeder-truth data is obtained**

That is the most credible, buildable, and extensible plan.

---

# 18. Short self-critique of this document

This document is deliberately exhaustive, but it still depends on a central assumption: that a representative-feeder digital twin is an acceptable scientific and engineering target for the present phase.

If the project absolutely requires a literal exact feeder twin now, then the plan is not wrong — it is simply blocked by source-data availability. In that case the correct next move is not better architecture; it is better access.

That is the right place to be honest.

