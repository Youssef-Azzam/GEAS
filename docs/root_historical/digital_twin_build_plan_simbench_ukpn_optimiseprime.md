
# Digital Twin Build Plan: SimBench + UKPN + Optimise Prime

## 0. Purpose of this document

This document is the **full engineering plan** for building a digital twin stack around:

- **SimBench** as the solver-ready electrical backbone
- **Optimise Prime** as the real EV/depot behavior layer
- **UKPN** as the same-jurisdiction grid context layer

The goal is not to produce a vague concept note. The goal is to define:

1. what the twin is,
2. what it is **not**,
3. how the data should be ingested and transformed,
4. which algorithms should be used,
5. which alternative algorithms were considered,
6. which architecture should be built,
7. what can be implemented now,
8. what remains blocked by access or data limitations,
9. how to validate the system,
10. how to evolve the system into a stronger digital twin over time.

This plan is deliberately written in **layers**: overview first, then detailed architecture, then algorithm-level detail, then implementation steps, then validation, then risks and unknowns.

---

## 1. How this document was planned before writing it

Before writing the plan, the task itself was decomposed. The planning process matters, because if the planning is poor, the architecture becomes incoherent.

### 1.1 Planning Step 1 — define the target twin exactly

**Question asked:** What does "digital twin" mean in this project?

**Decision:** The target is **not** a naive "full exact real feeder twin from public data." The realistic target is a **calibrated, representative-feeder digital twin with real EV/depot behavior and real UK grid context**. If additional UKPN shared-access data is later granted, the same architecture can be upgraded toward a stronger real-feeder twin.

**Why this decision was made:** The project record already shows a strong distinction between benchmark-feeder studies, aggregated local-grid studies, and true feeder studies, and it explicitly states that open portal context is not the same thing as exact feeder topology or exact nodal truth.

**Self-critique:** This decision is intentionally conservative. It protects scientific honesty, but it also means the plan is optimizing for **defensible implementation** rather than maximum marketing language. If later a deeper UKPN access package is granted, this target should be revised upward.

### 1.2 Planning Step 2 — choose the baseline architecture

**Question asked:** Should the architecture start from UKPN and then add everything else, or should it start from SimBench?

**Decision:** The baseline architecture is **SimBench-centered hybridization**:

**Optimise Prime + UKPN context -> bridge layer -> SimBench solver backbone**

**Why this decision was made:** SimBench is solver-ready now. UKPN is context-rich but only partially solver-ready in public form. Optimise Prime is operationally rich but not a native feeder model. Therefore the lowest-risk architecture is to preserve SimBench as the electrical execution substrate while progressively replacing or augmenting parts of its synthetic assumptions with UKPN-backed context.

**Self-critique:** This is the best architecture for an MVP and for thesis-safe delivery, but it does bias the plan toward continuity with the current stack. A future version of the project may justify a UKPN-first or CIM-first architecture if access improves.

### 1.3 Planning Step 3 — identify the true integration bottleneck

**Question asked:** What is the real blocker? Is it just missing P/Q values?

**Decision:** The real bottleneck is **not only** missing P/Q. The true blocker is the absence of a public, exact, end-to-end, depot-to-LV-bus connectivity chain with electrical parameters and trustworthy node assignment.

**Why this decision was made:** If topology, placement, and parameters are all incomplete, the system cannot honestly claim a true feeder twin even if some load values exist.

**Self-critique:** This is the most important planning decision in the whole document. If this step is misunderstood, every downstream phase becomes misleading. The plan therefore repeats this point many times on purpose.

### 1.4 Planning Step 4 — define the implementation phases

**Question asked:** What is the natural build order?

**Decision:** The plan is split into nine engineering phases:

1. Scope and governance
2. Source acquisition and access control
3. Canonical data model and ERD implementation
4. Spatial and asset matching
5. Temporal harmonization
6. Electrical parameterization and calibration
7. Solver and scenario engine
8. Validation and uncertainty
9. Packaging, services, and deployment

**Why this decision was made:** This order follows the logic of data dependencies. You cannot validate before you harmonize. You cannot harmonize before you canonicalize. You cannot canonicalize before you know exactly what you can access.

**Self-critique:** This phase order is technically correct, but in practice some work will run in parallel. For example, architecture work and data acquisition work should overlap.

### 1.5 Planning Step 5 — define where algorithms matter

**Question asked:** Which parts are mostly ETL and which parts are true algorithmic research?

**Decision:** The project has five algorithmically important zones:

1. **Entity and asset matching**
2. **Spatial candidate assignment**
3. **Load allocation / reconstruction**
4. **Power-flow and screening**
5. **Repair, uncertainty, and surrogate acceleration**

**Why this decision was made:** Those are the places where alternative methods materially change the result.

**Self-critique:** This step may still underspecify data-governance and reproducibility engineering, which are not “algorithms” but are just as important. That gap is corrected later in the document.

### 1.6 Planning Step 6 — explicitly record what cannot be fully planned yet

**Question asked:** Are there any parts that cannot be fully specified now?

**Decision:** Yes. A few parts cannot be fully specified because they depend on data or access that are not yet available in the public record.

**Main examples:**
- exact depot-to-feeder or charger-to-LV-bus mapping in UKPN,
- full LTDS CIM access if the dataset remains shared-only,
- exact final schema of some source files before download,
- policy or legal restrictions on republishing certain derived subsets,
- true phase-level placement without additional utility detail.

**Self-critique:** This is not a weakness of the plan. This is a necessary honesty boundary. A good technical plan distinguishes between what is designed and what is currently unknowable.

---

## 2. Executive summary

The recommended digital twin path is:

> **Build a calibrated representative-feeder digital twin now, and design the architecture so it can later upgrade into a stronger UKPN-led twin if more access is granted.**

In concrete terms:

- **SimBench** remains the solver-ready electrical skeleton.
- **Optimise Prime** contributes the real depot EV behavior, building load, charging telemetry, and flexibility/event logic.
- **UKPN** contributes the same-jurisdiction asset, transformer, feeder, substation, demand, and planning context.
- A **bridge layer** maps the depot world and UKPN world into the SimBench world.
- A **solver layer** generates time-indexed node injections and constraint contexts for AC power flow, screening, repair, and labeling.

This means the twin will be:

- **physically grounded enough** to run real solver studies,
- **behaviorally grounded enough** to reflect real fleet charging behavior,
- **geographically grounded enough** to claim same-jurisdiction context,
- but **not yet** a true exact public LV feeder twin unless deeper network data becomes available.

That is the central design principle of the whole document.

---

## 3. What the digital twin is, and what it is not

### 3.1 What it is

In this project, a digital twin is a software system that maintains a consistent representation of:

- the electrical network model,
- the EV/depot loads applied to that model,
- the context and constraints associated with the real operating region,
- the simulation or screening outputs over time,
- and the uncertainty or confidence attached to those outputs.

The twin does not have to be real-time to be valid. For this project, the twin can begin as an **offline scenario twin** and only later evolve toward an online or near-online advisory twin.

### 3.2 What it is not

It is not just a dashboard.
It is not just a simulator.
It is not just a data warehouse.
It is not just a GIS layer.

It is a **joined system** in which the data model, the solver model, and the operating assumptions all agree.

### 3.3 The three maturity levels of the twin

To avoid confusion, the twin should be explicitly classified into one of three maturity levels.

#### Level A — Representative-feeder twin

This is the immediate target.

- SimBench provides the electrical graph.
- Real EV/depot behavior is layered onto it.
- UKPN data calibrates and localizes it.
- The result is **not** claimed to be the true exact feeder.

This is the correct current target.

#### Level B — Calibrated contextual twin

This is the medium-term target.

- UKPN aggregate demand, transformer, and feeder context are used to select and calibrate the SimBench feeder more tightly.
- Mapping and allocation methods become more constrained and more evidence-backed.
- Validation against UKPN time series becomes stronger.

This is the best realistic upgrade path under public or semi-open access.

#### Level C — Exact feeder twin

This is the long-term aspirational target.

- Exact feeder topology is known.
- Exact asset-to-bus placement is known.
- Electrical parameters are trusted.
- Depot or charger placement on that feeder is trusted.

This cannot be honestly claimed until the missing path data is available.

---

## 4. Core design principles

### 4.1 Principle 1 — never hide the bridge layer

If the sources do not natively join, the join must be represented explicitly as a bridge table, candidate-assignment table, or curated crosswalk.

Do not bury this in code.
Do not hide it in a notebook cell.
Do not pretend the sources natively align.

### 4.2 Principle 2 — keep raw data and canonical data separate

Every source family must have:

- a **raw** ingestion representation,
- a **canonical** cleaned representation,
- and then any **derived** project-specific tables.

This preserves lineage and makes debugging possible.

### 4.3 Principle 3 — separate truth from inference

Every major table in the system should be classified as one of:

- **source truth**
- **cleaned source truth**
- **derived**
- **inferred**
- **manual crosswalk**
- **solver output**

That classification is not bookkeeping. It protects the scientific claims.

### 4.4 Principle 4 — optimize for an honest twin before a perfect twin

An honest hybrid twin is better than a fake exact twin.

---

## 5. The source families and their role in the twin

## 5.1 SimBench

SimBench is the grid skeleton.

It provides:

- buses / nodes,
- lines,
- transformers,
- external grid,
- loads,
- generators / RES / storage,
- profiles and time variation,
- and a benchmark identity that is solver-ready today.

Why SimBench matters:
it gives you the one thing the UK public portal ecosystem does not yet give you cleanly enough for an immediate build: a connected, solvable electrical graph.

Why SimBench is still limited:
its topology is benchmark topology, not a true local UK feeder.

### 5.2 Optimise Prime

Optimise Prime is the real EV/depot behavior layer.

It contributes, especially in WS2:

- depot assets,
- EV assets,
- charge-point assets,
- charge-point types,
- building load measurements,
- charge-point measurements,
- telematics,
- profiled connection rules,
- time-of-use throttling rules,
- flexibility events and dispatches,
- and summary slices for the trial logic.

Why Optimise Prime matters:
it provides the operating behavior, asset relationships, and demand patterns that SimBench alone cannot give you.

Why Optimise Prime is still limited:
it is not an electrical feeder model. It tells you what happened at the depot, not the exact public path through the local distribution network.

### 5.3 UKPN

UKPN is the real grid context layer.

It contributes, depending on access and chosen datasets:

- grid and primary sites,
- secondary sites,
- primary and secondary transformers,
- LTDS circuit and transformer tables,
- true peak demand,
- fault-level context,
- smart-meter feeder and substation demand aggregates,
- grid transformer operational flows,
- and potentially LTDS CIM if access is granted.

Why UKPN matters:
it gives the twin real same-country structure, demand context, and network context.

Why UKPN is still limited in public form:
the public portal is not yet the same thing as a complete openly solvable LV-to-depot feeder model.

---

## 6. The architecture choice study

This section compares the major architecture options.

### 6.1 Option A — SimBench-centered hybrid (recommended)

**Form:**
Optimise Prime + UKPN context -> bridge layer -> SimBench -> solver -> labels/dashboard/API

**Advantages**
- lowest engineering risk,
- keeps today’s solver pipeline alive,
- fastest route to a defendable digital twin,
- allows incremental UKPN enrichment,
- easiest to validate against current Project A.

**Disadvantages**
- the grid backbone remains synthetic,
- exact feeder claim remains unavailable,
- some realism lives in calibration rather than topology.

**When to choose it**
Choose this if you need a serious system within thesis/project timelines.

### 6.2 Option B — UKPN-first public-data twin

**Form:**
UKPN public datasets + Optimise Prime -> build network model directly -> solver

**Advantages**
- stronger same-jurisdiction story,
- lower benchmark dependence if it works,
- better UK narrative.

**Disadvantages**
- high risk of incomplete feeder graph,
- difficult node assignment,
- heavy manual crosswalking,
- may stall before honest PF quality is achieved.

**When to choose it**
Choose only if you are willing to accept a high risk of delay and a high ETL burden.

### 6.3 Option C — UKPN shared-data / CIM-first twin

**Form:**
UKPN LTDS CIM + operational datasets + Optimise Prime -> network builder -> solver

**Advantages**
- strongest path toward a truly UK-native grid twin,
- much better electrical semantics if access is granted,
- lowers dependence on benchmark feeders over time.

**Disadvantages**
- depends on access,
- requires significant model-conversion engineering,
- could still miss last-mile depot placement.

**When to choose it**
Choose when shared data is approved and the project can absorb model-engineering work.

### 6.4 Option D — SMART-DS / OpenDSS migration hybrid

**Form:**
SMART-DS + external EV dataset (Optimise Prime or other) -> OpenDSS / converted solver stack

**Advantages**
- stronger synthetic distribution realism than many benchmarks,
- excellent long-term research ceiling,
- detailed feeder-scale distribution modeling.

**Disadvantages**
- not a drop-in replacement for the current stack,
- OpenDSS-native ecosystem,
- conversion and semantics work are significant,
- weaker same-UK story unless heavily hybridized.

**When to choose it**
Choose for long-term research, not as the primary MVP path.

### 6.5 Option E — Swiss synthetic hybrid

**Form:**
Swiss synthetic grid + external EV data -> hybrid solver model

**Advantages**
- coherent grid-side synthetic network,
- easier electrical modeling than portal-stitching.

**Disadvantages**
- weak same-geography story,
- still a hybrid,
- migration work still required.

**When to choose it**
Choose as a research alternative, not the main product line.

### 6.6 Decision

**Recommended mainline architecture:** Option A  
**Recommended strategic upgrade path:** Option C  
**Recommended research comparison path:** Option D

---

## 7. Full system architecture

## 7.1 Layered architecture

```mermaid
flowchart TD
    A[Source Layer] --> B[Raw Ingestion Layer]
    B --> C[Canonical Data Layer]
    C --> D[Bridge and Assignment Layer]
    D --> E[Scenario and Solver Layer]
    E --> F[Validation and Calibration Layer]
    E --> G[Dataset / Label Export Layer]
    E --> H[API / Dashboard / Twin Service Layer]
```

### 7.2 Source layer

This layer contains the external datasets:

- SimBench files
- Optimise Prime released files
- UKPN portal datasets
- optional auxiliary spatial datasets

### 7.3 Raw ingestion layer

This layer stores the sources close to download form.

Examples:
- raw SimBench CSVs
- raw Optimise Prime asset/event tables
- raw UKPN exports or API pulls

Purpose:
- preserve provenance,
- enable replay,
- keep the exact source visible,
- support schema drift monitoring.

### 7.4 Canonical data layer

This layer converts raw source records into stable relational entities.

Examples:
- `depot`
- `chargepoint`
- `vehicle`
- `building_load_measurement`
- `secondary_site`
- `grid_primary_site`
- `sb_node`
- `sb_line`
- `sb_transformer`

Purpose:
- separate file format from business meaning,
- stabilize joins,
- support clean ERD semantics.

### 7.5 Bridge and assignment layer

This layer is the heart of the hybrid twin.

Examples:
- depot-to-UKPN candidate assignment
- UKPN secondary-to-SimBench substation mapping
- depot-to-SimBench node assignment
- non-EV load allocation
- transformer ID crosswalks

Purpose:
- explicitly encode uncertainty and assignments,
- avoid hidden assumptions,
- support manual review and confidence scoring.

### 7.6 Scenario and solver layer

This layer creates and evaluates electrical scenarios.

Examples:
- time-indexed injection tables,
- scenario manifests,
- AC power-flow outputs,
- stress/violation tables,
- repair outputs.

### 7.7 Validation and calibration layer

This layer compares the synthetic or hybrid model to UKPN context.

Examples:
- feeder-level demand matching,
- transformer utilization comparison,
- peak matching,
- voltage plausibility,
- uncertainty ranges.

### 7.8 Service layer

This layer exposes the twin to users or downstream systems.

Examples:
- API
- dashboard
- dataset export
- ML labeling output
- schedule screening endpoint

---

## 8. End-to-end data flow

```mermaid
flowchart LR
    OP[Optimise Prime] --> RAW[Raw lake]
    UK[UKPN] --> RAW
    SB[SimBench] --> RAW

    RAW --> CAN[Canonical model]
    CAN --> BRG[Bridge layer]
    BRG --> SCN[Scenario builder]
    SCN --> SOL[Power-flow solver]
    SOL --> VAL[Validation and calibration]
    SOL --> EXP[Exports / labels / APIs]
```

This is the shortest complete description of the system.

Reminder:
the sources do not directly talk to the solver.
They first become canonical entities.
Then they are bridged.
Then scenarios are built.
Then the solver runs.

---

## 9. Algorithms register and options study

This section lists the algorithms that should be used, and compares them with alternatives.

## 9.1 Asset and entity matching

### Problem

Match records that refer to the same real-world asset across different datasets.

### Main candidate algorithms

| Algorithm | Best use | Strengths | Weaknesses | Recommendation |
|---|---|---|---|---|
| Exact key join | When stable IDs exist | Fast, interpretable, deterministic | Rare across cross-ecosystem data | Use first wherever available |
| Rule-based deterministic join | Depot to site, charge point to serial, asset families | Easy to debug, easy to defend | Brittle if fields drift | Use in MVP |
| Jaro-Winkler / Levenshtein fuzzy matching | Name cleaning, substation/depot name near-match | Simple and effective on naming noise | Weak when names are semantically different | Use as second-pass scorer |
| TF-IDF / BM25 similarity | Longer text/site description matching | Good for structured text | Needs tuning | Optional enhancement |
| Embedding similarity | Rich semantic matching | Strong for messy naming | Harder to explain, needs model ops | Use only after deterministic baseline |
| Hungarian assignment / bipartite matching | Global one-to-one assignment | Prevents duplicate matches | Requires scoring matrix | Use when many candidates exist |
| Bayesian record linkage | Probabilistic matching | Handles uncertainty well | More engineering and tuning | Later-phase upgrade |

### Recommended sequence

1. exact joins,
2. deterministic rules,
3. fuzzy-name scoring,
4. spatial filtering,
5. global assignment,
6. human review for low-confidence cases.

### Self-critique

This sequence prioritizes interpretability over maximum machine-learning cleverness. That is deliberate. Early-stage data fusion should be auditable.

## 9.2 Spatial candidate assignment

### Problem

Assign an Optimise Prime depot to a plausible UKPN network context.

### Main candidate algorithms

| Algorithm | Best use | Strengths | Weaknesses | Recommendation |
|---|---|---|---|---|
| Point-in-polygon | If depot coordinates are known and service areas exist | Very simple and intuitive | Service areas are not topology | Use when coordinates exist |
| Nearest substation / nearest site | First-pass candidate generation | Fast and easy | Can be electrically wrong | Use only as weak candidate generator |
| Capacity-filtered nearest match | Candidate generation with electrical screening | Better realism than pure nearest | Still heuristic | Use in MVP |
| Multi-factor scoring | Combine region, capacity, postcode, meter/site context | Transparent and tunable | Requires weights | Recommended baseline |
| Bayesian candidate ranking | Uncertainty-aware ranking | Stronger probabilistic output | More complex | Phase 2+ |
| Graph-based service restoration / feeder tracing | If exact network graph exists | Closest to truth | Needs topology | Only with shared data |

### Recommended sequence

- Start with **region filter** and **site/meter clues**
- Add **spatial proximity**
- Add **capacity plausibility**
- Score candidates
- Keep top-k candidates, not only one
- Manual review on low-confidence cases

### Self-critique

This approach is honest but not magical. Without exact feeder graph data, this remains candidate assignment, not exact placement.

## 9.3 Archetype matching: UKPN context to SimBench feeder

### Problem

Choose which SimBench feeder or substation archetype best represents the UKPN context.

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Manual expert selection | Interpretable | Slow and subjective | Use for first 1–3 pilots |
| Weighted feature similarity | Fast, transparent | Depends on feature design | Recommended baseline |
| k-nearest neighbors on feeder feature vector | Easy to operationalize | Needs normalized features | Recommended |
| Hierarchical clustering of archetypes | Good for taxonomy building | Not a direct final matcher | Use for exploratory analysis |
| Metric learning / embedding retrieval | Flexible | Overkill early on | Later-phase only |

### Recommended feature set

For each UKPN candidate area / feeder / transformer context, construct a feature vector including:

- nominal voltage level
- transformer capacity or rating distribution
- customer count
- peak demand
- feeder length proxy if available
- urban/rural class if inferable
- DER/LCT burden if available
- load shape class if inferable
- depot connection point kVA
- EV fleet scale at site

Then compare against the same features extracted from SimBench archetypes.

### Recommended distance function

Use a weighted distance:

\[
d(x,y)=\sum_i w_i \cdot \frac{|x_i-y_i|}{s_i}
\]

where \(w_i\) is domain weight and \(s_i\) is scaling.

### Self-critique

The quality of archetype matching depends heavily on feature design. This must be validated, not assumed.

## 9.4 Load allocation and reconstruction

### Problem

UKPN feeder/substation data is aggregated. The solver needs nodal or element-level injections.

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Uniform allocation | Very simple | Physically weak | Not recommended except for debugging |
| Capacity-weighted allocation | Easy, more realistic | Still crude | Recommended baseline |
| Customer-count weighted allocation | Good when customer counts exist | Misses diversity and site type | Good baseline alternative |
| Hybrid capacity + customer weighting | Better realism | Needs calibration | Recommended baseline |
| Constrained least squares | More principled | Needs calibration targets | Recommended phase 2 |
| Bayesian hierarchical disaggregation | Strong uncertainty modeling | Complex | Research phase |
| NMF / matrix factorization | Useful for latent pattern extraction | Hard to defend physically alone | Use only as support method |

### Recommended baseline

Use a hybrid weighted allocation:

\[
w_i = \alpha \cdot \frac{S_i}{\sum S} + (1-\alpha)\cdot \frac{C_i}{\sum C}
\]

where:
- \(S_i\) = transformer or feeder capacity proxy,
- \(C_i\) = customer count proxy,
- \(\alpha\) = calibration weight.

Then allocate non-EV demand using those weights and calibrate the aggregate back to feeder/substation totals.

### Self-critique

This is still an inference method. It is acceptable only if clearly labeled as such and validated against aggregate measurements.

## 9.5 P and Q estimation

### Problem

Active power is easier to infer than reactive power. The solver needs both.

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Fixed power factor by asset class | Simple, transparent | Coarse | Recommended baseline |
| Power factor from direct measurements | Strong when available | Not always available | Use whenever available |
| Power factor from charger type | Better than fixed global PF | Still approximate | Recommended baseline for EV loads |
| Regression on measured UKPN or building loads | Better context fit | Needs training data | Phase 2 |
| Physics-informed estimation from apparent power and site rules | Strong when enough metadata exists | Needs additional fields | Use where possible |

### Recommended baseline

- For building load: use measured PF where available.
- For charger load: assume a charger-class PF, default near-unity if evidence is lacking.
- For non-EV background load: use feeder/transformer class PF assumptions and calibrate sensitivity.

### Self-critique

Reactive power is one of the easier places to create false precision. The plan should always keep PF assumptions visible in metadata.

## 9.6 Power-flow algorithms

### Problem

Which solver approach should be used?

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| AC Newton-Raphson (`runpp`) | Standard, accurate, already aligned with current stack | Slower than simplified methods | **Main authoritative solver** |
| Backward-forward sweep | Strong for radial distribution systems | Less general | Use as a screening or cross-check method |
| DC power flow | Fast | Not suitable for distribution voltage/thermal realism | Use only as coarse prefilter |
| Three-phase AC (`runpp_3ph`) | More realistic for LV asymmetry | More complex data demands | Later-phase upgrade |
| OpenDSS / PyDSS | Strong distribution realism, time-series rich | Different model ecosystem | Alternative branch, not MVP |
| `runpp_pgm` / accelerated backends | Faster on some cases | Compatibility/coverage limits | Evaluate as performance enhancement |

### Recommended solver strategy

- Use **balanced AC Newton-Raphson** in pandapower as the authoritative baseline.
- Use **time-series simulation** for scenario windows.
- Add **backward-forward sweep** only if a radial-specific secondary screening path is useful.
- Add **3-phase** only after the data model actually supports it.
- Use **DC** only for very rough screening or optimization warm starts.

### Self-critique

It is tempting to introduce too many solver variants too early. The plan should keep one authoritative solver path for scientific reproducibility.

## 9.7 Scenario generation algorithms

### Problem

How should the twin generate operating conditions?

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Grid search / exhaustive combinations | Transparent | Explodes combinatorially | Only for tiny spaces |
| Random Monte Carlo | Easy, flexible | Can miss corners | Recommended baseline |
| Latin Hypercube Sampling | Better coverage than naive random | Slightly more setup | Recommended for structured studies |
| Sobol / quasi-random sequences | Strong coverage | Slightly more advanced | Good option for large studies |
| Event-based replay from real data | Realistic | Limited diversity | Must be included |
| Adversarial scenario search | Good for edge stress testing | More complex | Later phase |

### Recommended scenario portfolio

Use a mixed scenario factory:
- historical replay,
- calibrated stochastic Monte Carlo,
- Latin Hypercube for parameter sweeps,
- boundary stress scenarios.

### Self-critique

A twin that only replays history is too narrow. A twin that only samples synthetic scenarios is not grounded enough. Both are needed.

## 9.8 Repair and control algorithms

### Problem

What happens when the candidate schedule violates the grid?

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Rule-based greedy clipping | Simple, robust, explainable | Myopic | Recommended first repair layer |
| Priority-based throttling | Operationally intuitive | Needs good priority logic | Recommended early |
| MILP schedule repair | Strong global control | Can be heavy | Recommended phase 2 |
| AC OPF | Physically meaningful | Harder, slower, more fragile | Long-term upgrade |
| SOCP / LinDistFlow relaxations | Scalable | Approximate | Optional intermediate step |
| MPC | Good for rolling horizons | More complexity | Future service layer |
| MARL / learned control | Research-rich | High uncertainty and high tuning burden | Future only |

### Recommended strategy

- Phase 1: rule-based repair + priority logic
- Phase 2: MILP-based constrained repair
- Phase 3: optional OPF / MPC branch
- MARL remains research-only until the twin is stable

### Self-critique

This is intentionally conservative. It avoids jumping into RL before the basic twin is trusted.

## 9.9 Uncertainty and risk algorithms

### Problem

How to represent the uncertainty created by hybridized data and inferred mappings?

### Candidate algorithms

| Algorithm | Strengths | Weaknesses | Recommendation |
|---|---|---|---|
| Deterministic point estimate only | Simple | Hides uncertainty | Not acceptable alone |
| Sensitivity analysis | Easy to explain | Limited probabilistic meaning | Recommended baseline |
| Bootstrap / resampling | Strong and simple | Needs enough scenarios | Recommended |
| Monte Carlo over mappings and PF assumptions | Good uncertainty propagation | More compute | Recommended phase 2 |
| Bayesian model averaging | Elegant | More complexity | Optional |
| Quantile regression | Good for surrogate uncertainty | Not full epistemic view | Phase 3 |
| Conformal prediction | Nice finite-sample guarantees for surrogate outputs | Needs prediction model | Future layer |

### Recommended uncertainty stack

- deterministic base result,
- plus sensitivity bands on:
  - depot placement,
  - PF assumptions,
  - non-EV load allocation,
  - reactive power assumptions,
- plus Monte Carlo over candidate assignments for high-impact studies.

### Self-critique

If uncertainty is not tracked, the twin becomes overconfident. This is especially dangerous in the bridge layer.

---

## 10. Detailed system architecture

## 10.1 Data architecture

```mermaid
flowchart TB
    S1[SimBench files]
    S2[Optimise Prime files]
    S3[UKPN portal exports]
    S4[Auxiliary spatial/context files]

    S1 --> R1[Raw SimBench zone]
    S2 --> R2[Raw Optimise Prime zone]
    S3 --> R3[Raw UKPN zone]
    S4 --> R4[Raw auxiliary zone]

    R1 --> C1[Canonical SimBench]
    R2 --> C2[Canonical Optimise Prime]
    R3 --> C3[Canonical UKPN]
    R4 --> C4[Canonical auxiliary]

    C1 --> B[Bridge / assignment layer]
    C2 --> B
    C3 --> B
    C4 --> B

    B --> P[Scenario preparation]
    P --> PF[Power flow / screening]
    PF --> V[Validation]
    PF --> E[Exports / dashboard / API]
```

## 10.2 Service architecture

```mermaid
flowchart LR
    A[Ingestion service] --> B[Canonicalization service]
    B --> C[Matching service]
    C --> D[Scenario builder]
    D --> E[Solver service]
    E --> F[Validation service]
    E --> G[Dataset export service]
    E --> H[Schedule screening API]
    F --> I[Calibration / tuning service]
    I --> C
    I --> D
```

## 10.3 Data contracts

The system needs four core contracts.

### Contract 1 — asset contract

Defines:
- depot,
- charge point,
- socket,
- vehicle,
- EV type,
- site,
- substation,
- transformer,
- node.

### Contract 2 — time-series contract

Defines:
- timestamp,
- resolution,
- timezone,
- p,
- q,
- measurement quality,
- source family,
- aggregation level.

### Contract 3 — mapping contract

Defines:
- source asset,
- target asset,
- mapping method,
- confidence,
- human review status,
- valid_from / valid_to.

### Contract 4 — solver contract

Defines:
- scenario_id,
- timestamp,
- node_id,
- p_mw,
- q_mvar,
- source_mix,
- uncertainty flags,
- validation tags.

---

## 11. Full implementation plan by phase

## Phase 0 — governance, scope, and repository discipline

### Objective

Create the non-negotiable engineering scaffolding before any modeling begins.

### Deliverables

- repository layout,
- data catalog,
- access matrix,
- naming conventions,
- schema versioning strategy,
- twin maturity statement,
- claim boundaries.

### Tasks

1. Lock the twin maturity target as **representative-feeder twin** for phase 1.
2. Create a dataset register with access state:
   - public open,
   - portal login,
   - shared,
   - unavailable,
   - derived.
3. Create data sensitivity tags:
   - public benchmark,
   - public utility,
   - public EV trial,
   - derived,
   - non-public placeholder.
4. Decide storage zones:
   - raw,
   - canonical,
   - bridge,
   - solver,
   - analytics.
5. Freeze table naming and lineage rules.

### Algorithms used

No heavy algorithm here. This is governance.

### Self-critique

This phase is easy to skip and expensive to regret. If omitted, the project later loses provenance and claim discipline.

---

## Phase 1 — source acquisition and ingestion

### Objective

Download, version, and register all usable sources.

### SimBench tasks

1. Select the exact SimBench feeder families to use.
2. Download the benchmark CSVs and profile files.
3. Register version, code, and scenario identity.
4. Validate file presence and schema.

### Optimise Prime tasks

1. Download the public release via the official portal route.
2. Acquire the guidance PDF alongside the data.
3. Register WS1, WS2, and WS3 families separately.
4. Identify which files are raw source and which are already summarized.

### UKPN tasks

1. Download or export the public portal datasets used in the plan.
2. Register access status for each:
   - open page only,
   - login required,
   - shared data request,
   - external storage instructions.
3. Preserve metadata and last-modified info where possible.
4. Freeze a snapshot date for reproducibility.

### Algorithms used

- schema fingerprinting,
- file hashing,
- contract-based validation,
- dataset version registry.

### Alternative options

- ad hoc manual download,
- “latest always wins” ingestion,
- no version control.

These are rejected.

### Self-critique

The plan assumes repeated re-download is possible. In practice, portals change, so the project must snapshot what it uses.

---

## Phase 2 — canonical data model and ERD realization

### Objective

Turn each source into stable domain entities.

### SimBench canonicalization

Create stable entities for:
- nodes,
- lines,
- transformers,
- loads,
- generation,
- storage,
- profiles,
- coordinates,
- external grid.

### Optimise Prime canonicalization

Create stable entities for:
- depot,
- charge point type,
- charge point,
- socket,
- EV type,
- vehicle,
- building site,
- building load measurement,
- CP measurement,
- profiled connection plan and interval,
- TOU plan and interval,
- flexibility plan, interval, dispatch.

### UKPN canonicalization

Create stable entities for:
- grid/primary site,
- secondary site,
- primary transformer,
- secondary transformer,
- LTDS circuit,
- LTDS transformer 2W / 3W,
- peak demand,
- fault level,
- smart-meter feeder and substation half-hourly demand,
- grid transformer monthly and half-hourly operational records.

### Algorithms used

- deterministic parsing,
- schema coercion,
- field normalization,
- CDC log flattening,
- unit normalization,
- time normalization.

### Alternative options

- keep everything in raw files only,
- direct notebook joins,
- one massive denormalized table.

These are rejected.

### Self-critique

This phase may look like “just data engineering,” but it is where the scientific backbone of the twin is established. If canonicalization is sloppy, every later result inherits that sloppiness.

---

## Phase 3 — spatial and asset matching

### Objective

Create the first trustworthy bridge between Optimise Prime and UKPN, and between UKPN and SimBench.

### Step 3.1 — depot candidate assignment into UKPN context

Inputs:
- depot records,
- DNO region,
- connection point kVA,
- power meter site clues,
- postcode/location clues if available,
- UKPN primary and secondary site layers,
- transformer capacities,
- feeder/substation aggregates.

Outputs:
- depot-to-secondary-site candidate table,
- candidate score,
- confidence,
- review status.

### Step 3.2 — secondary/primary UKPN context to SimBench archetype selection

Inputs:
- UKPN context features,
- SimBench feeder features.

Outputs:
- chosen archetype feeder or ranked top-k archetypes,
- similarity score,
- rationale.

### Step 3.3 — final depot-to-SimBench node assignment

Inputs:
- chosen archetype,
- depot candidate mapping,
- depot demand scale,
- capacity compatibility.

Outputs:
- depot-to-node mapping,
- socket-to-node or aggregate-to-node assignment.

### Algorithms used

- deterministic rules,
- fuzzy matching,
- feature-based similarity scoring,
- k-nearest archetype retrieval,
- Hungarian assignment for one-to-one site matching if needed,
- manual review for low-confidence assignments.

### Alternative options

- nearest substation only,
- random placement,
- full graph tracing without data,
- learned matching from tiny supervision.

Rejected or deferred.

### Self-critique

This phase is the first place where the twin can quietly become dishonest. The plan must never let a low-confidence spatial guess look like a true feeder join.

---

## Phase 4 — temporal harmonization

### Objective

Bring all data to a common simulation time base.

### Recommended time base

Use a canonical **30-minute** time grid for the first integrated twin, because:
- UKPN smart-meter context is half-hourly,
- UKPN operational context often aligns well at half-hourly or monthly / coarser levels,
- Optimise Prime can be downsampled or aggregated,
- SimBench scenarios can be projected onto the same horizon.

Keep minute-level source data in storage, but generate half-hour canonical views for integration.

### Tasks

1. Normalize all timestamps to UTC.
2. Create a canonical time dimension.
3. Resample building-load measurements.
4. Resample or aggregate CP measurements.
5. Expand event intervals from profiled connections, TOU rules, and flex dispatch.
6. Align SimBench profiles to the same horizon.
7. Define missing-data behavior:
   - forward fill only where physically defensible,
   - no silent interpolation over long gaps,
   - mark imputed points.

### Algorithms used

- resampling,
- time-window expansion,
- forward fill for short sensor gaps,
- linear interpolation for continuous analog signals only when justified,
- event-to-timeslot expansion.

### Alternative options

- keep every source in native time resolution,
- force minute-level end-to-end,
- force hourly end-to-end.

The plan rejects those as default choices.

### Self-critique

Half-hour is practical, not perfect. If a specific study needs fast CP dynamics or protection behavior, a finer time step is required.

---

## Phase 5 — electrical parameterization and calibration

### Objective

Turn the bridged hybrid into a calibrated solver model.

### Step 5.1 — map aggregate UKPN context onto the chosen SimBench feeder

Tasks:
- rescale feeder-level demand,
- rescale transformer loading targets,
- compare peak conditions,
- align voltage level and network class.

### Step 5.2 — derive depot background load and EV load separately

Tasks:
- aggregate building devices by depot,
- aggregate CP telemetry by depot,
- subtract and compare where needed,
- align with site connection point.

### Step 5.3 — allocate non-EV load to nodes

Tasks:
- create weighting scheme,
- allocate aggregate demand to buses,
- preserve total feeder/substation demand,
- record uncertainty.

### Step 5.4 — assign reactive power assumptions

Tasks:
- derive measured PF where possible,
- set charger PF assumptions,
- create configurable PF policy per asset class.

### Algorithms used

- weighted allocation,
- constrained scaling,
- PF assignment,
- calibration against aggregate targets,
- optional least-squares correction.

### Alternative options

- zero reactive power everywhere,
- use only nameplate ratings,
- trust raw benchmark scaling unchanged.

Rejected.

### Self-critique

This phase is where the twin becomes physically useful, but also where hidden assumptions can accumulate. Every parameterization assumption must be stored as data, not just code.

---

## Phase 6 — scenario engine and solver pipeline

### Objective

Create reproducible scenarios and run authoritative electrical screening.

### Step 6.1 — scenario manifest

Each scenario must record:
- feeder archetype,
- depot assignment,
- date/time horizon,
- load scaling,
- DER assumptions,
- EV fleet state,
- confidence tags,
- uncertainty perturbation settings.

### Step 6.2 — build solver injections

Construct:
- baseline non-EV injection,
- depot background load injection,
- EV charging injection,
- optional DER/storage injections,
- total nodal P/Q time series.

### Step 6.3 — run solver

Baseline:
- pandapower balanced AC PF (`runpp`)

Optional:
- time-series controller loop
- backward-forward sweep cross-check
- 3-phase later

### Step 6.4 — convergence handling

Tasks:
- detect failures,
- retry with alternative initialization,
- record divergence conditions,
- flag scenarios instead of silently dropping them.

### Step 6.5 — calculate outputs

Outputs include:
- bus voltages,
- line loadings,
- transformer loadings,
- slack behavior,
- constraint violations,
- cumulative stress metrics.

### Algorithms used

- AC Newton-Raphson,
- time-series power-flow loop,
- contingency-style screening if needed,
- failure handling / fallback policies.

### Alternative options

- DC-only,
- static peak-only studies,
- load flow with unrecorded approximations.

Rejected as mainline.

### Self-critique

If the solver stack becomes too complex too early, debugging will collapse. Keep one authoritative path, then add alternative solvers only as controlled experiments.

---

## Phase 7 — stress labeling, repair, and twin intelligence

### Objective

Turn raw solver outputs into useful twin intelligence.

### Stress outputs

Compute:
- voltage violation duration,
- voltage violation magnitude,
- line overload area,
- transformer overload area,
- peak stress,
- risk score over horizon.

### Repair outputs

Build:
- rule-based schedule clipping,
- charging-rate reduction,
- priority-aware sequencing,
- optional MILP repair.

### Surrogate outputs (later)

Build surrogate models only after the physics pipeline is stable.

Possible models:
- XGBoost,
- MLP,
- GNN,
- temporal models.

### Algorithms used

- weighted stress aggregation,
- greedy repair,
- MILP repair,
- optional OPF / relaxed OPF later,
- optional surrogate models later.

### Alternative options

- jump directly to RL,
- jump directly to black-box ML screening without physics labels.

Rejected for MVP.

### Self-critique

The repair logic can become a second thesis by itself. It must stay scoped. Rule-based + MILP is enough for the core twin plan.

---

## Phase 8 — validation, calibration, and uncertainty

### Objective

Prove the twin is useful and measure where it is weak.

### Validation layer 1 — internal consistency

Questions:
- do all joins resolve?
- do all depots have a mapping status?
- do time windows align?
- do aggregated EV power totals match source expectations?

### Validation layer 2 — aggregate reality checks

Questions:
- do modeled feeder/substation totals resemble UKPN smart-meter aggregates?
- do peak shapes resemble observed context?
- do depot limits behave plausibly under profiled connections and flex rules?

### Validation layer 3 — electrical plausibility

Questions:
- do voltage ranges look plausible?
- do overloads happen in structurally believable locations?
- does increased EV demand affect the expected bottlenecks?

### Validation layer 4 — sensitivity and uncertainty

Questions:
- how much do results move if depot-to-node assignment changes?
- how much do results move if PF assumptions change?
- how much do results move if non-EV allocation changes?

### Algorithms used

- MAE / RMSE on aggregate load comparison,
- peak-alignment error,
- rank correlation for stressed assets,
- Monte Carlo sensitivity,
- bootstrap confidence intervals.

### Alternative options

- only visual inspection,
- no uncertainty reporting,
- validation only against the benchmark.

Rejected.

### Self-critique

This phase is the difference between a demo and a defendable twin. It should not be postponed.

---

## Phase 9 — packaging, services, and deployment

### Objective

Move from research pipeline to usable system components.

### Components to package

1. data ingestion jobs
2. canonicalization jobs
3. matching / bridge jobs
4. scenario builder
5. solver service
6. validation service
7. export service
8. screening API
9. dashboard data mart

### Recommended service sequence

- first package as batch jobs,
- then expose as an internal API,
- then build dashboard/API loop,
- only then consider online or quasi-online synchronization.

### Why this order matters

Because the twin’s scientific validity must exist before service polish.

### Self-critique

A productized shell without a validated core is worse than a strong research pipeline.

---

## 12. Full data-model build sequence

This is the practical order to build the tables.

### Stage A — source registry
Build:
- dataset registry
- file inventory
- access matrix
- schema registry

### Stage B — raw zone
Build raw source tables for:
- SimBench files
- Optimise Prime files
- UKPN exports

### Stage C — canonical source tables
Build:
- all stable source entities
- measurement tables
- profile tables
- context tables

### Stage D — bridge tables
Build:
- candidate assignment tables
- confidence tables
- crosswalk tables
- manual review tables

### Stage E — derived time-series
Build:
- depot background load
- depot EV load
- depot headroom
- non-EV allocation
- scenario manifests

### Stage F — solver input tables
Build:
- injection time series
- constraint time series
- simulation manifests

### Stage G — output tables
Build:
- bus result time series
- line result time series
- transformer result time series
- stress summary
- repair proposal
- label export

---

## 13. Full algorithm selection summary

This section condenses the full algorithm study into decisions.

| Problem | Selected baseline | Why | Strong alternatives | Why not baseline now |
|---|---|---|---|---|
| Asset matching | deterministic + fuzzy + review | interpretable and auditable | embedding matchers, Bayesian linkage | too opaque or too heavy early |
| Spatial assignment | multi-factor candidate scoring | best balance of realism and explainability | full graph tracing, Bayesian spatial inference | need more network detail |
| Archetype selection | weighted feature similarity + kNN | simple and tunable | metric learning | overkill early |
| Non-EV load allocation | hybrid capacity/customer weighting | physically plausible baseline | least squares, Bayesian disaggregation | needs more calibration data |
| Reactive power | measured PF when available; class-based PF otherwise | transparent | learned PF estimator | weak evidence base initially |
| Solver | pandapower AC NR | current stack compatible and authoritative | BFS, OpenDSS, 3-phase | secondary or future branches |
| Scenario sampling | historical replay + Monte Carlo + Latin Hypercube | broad and balanced | adversarial search | not phase 1 |
| Repair | rule-based + MILP | pragmatic and defendable | OPF/MPC/RL | too heavy too soon |
| Uncertainty | sensitivity + Monte Carlo | honest and manageable | Bayesian full-stack uncertainty | more complex than needed early |

---

## 14. The full system architecture for the whole phase

This section states the final architecture by component.

### 14.1 Storage

- object store for raw files
- relational store / lakehouse for canonical tables
- feature store or analytics mart for scenario and validation outputs
- artifact store for plots, dashboards, and model exports

### 14.2 Compute

- ingestion workers
- ETL / canonicalization workers
- matching service
- scenario service
- solver service
- validation/calibration notebooks or jobs
- API layer
- dashboard frontend

### 14.3 Metadata

- dataset registry
- schema registry
- model registry for surrogates later
- run registry
- scenario registry
- assumption registry

### 14.4 Human-in-the-loop points

The architecture must explicitly support manual review at:
- depot-to-UKPN assignment
- UKPN-to-SimBench archetype mapping
- low-confidence transformer crosswalks
- outlier solver scenarios

### 14.5 Why human review is required

Because the bridge layer contains genuine uncertainty and should not be hidden behind false automation confidence.

---

## 15. What cannot be fully planned yet

This section exists because the task explicitly asked for parts that could not be planned.

### 15.1 Data access unknowns

The exact implementation of a UKPN-native feeder twin cannot be fully planned without knowing:

- whether LTDS CIM access is granted,
- what exact shared data fields are visible after access,
- whether more detailed operational-network joins are available,
- whether exact depot-to-feeder matching evidence can be obtained.

### 15.2 Exact file schema unknowns

Some exact source-file schemas may drift or vary by release. This affects:
- precise ETL parser definitions,
- type coercion edge cases,
- null-handling rules,
- naming conventions for certain source fields.

### 15.3 Missing public topology truth

The strongest unplanned part is the exact depot-to-LV-bus and charger-to-phase path. This is not a planning failure; it is a data-availability limitation.

### 15.4 Policy or platform limitations

No ChatGPT policy blocks the production of this plan.

However, two practical limits remain:

1. I cannot honestly invent non-public utility topology or hidden source fields that are not present in the accessible record.
2. I should not claim exact real-feeder details where the accessible data only supports representative-feeder logic.

### 15.5 Context-window limitations

The context window is large enough for planning, but not enough to guarantee that every future raw file schema edge case is already known. Therefore the plan includes parser hardening and schema drift handling instead of pretending the schemas are frozen forever.

### 15.6 Legal / licensing limitations

Public-data licensing and redistribution must be checked per dataset snapshot. The architecture can plan for ingestion, but actual packaging and republishing policies must follow the source licenses active at the time of download.

---

## 16. What success looks like

### 16.1 Minimum viable twin

A minimum viable twin is achieved when the system can:

1. ingest SimBench, Optimise Prime, and selected UKPN context datasets,
2. canonicalize them,
3. map one or more depots into candidate UKPN context,
4. assign those depots into a SimBench feeder archetype,
5. produce time-indexed nodal P/Q injections,
6. run AC power flow across a scenario horizon,
7. output violations, stress, and confidence tags,
8. clearly distinguish measured truth from inferred bridges.

### 16.2 Strong phase-2 twin

A strong phase-2 twin is achieved when the system can additionally:

1. calibrate against UKPN aggregate feeder/substation demand,
2. run uncertainty sweeps over candidate assignments,
3. produce repair proposals,
4. support a schedule-screening API,
5. maintain a robust data lineage and run registry.

### 16.3 Long-term high-end twin

A high-end twin is achieved when the system can additionally:

1. replace or heavily reduce dependence on SimBench,
2. ingest a stronger UKPN-native connectivity model,
3. support phase-aware or 3-phase simulation,
4. run advanced control or MPC/OPF loops,
5. support quasi-online updates.

---

## 17. Concrete 30 / 60 / 90 day plan

## First 30 days

- freeze dataset inventory
- freeze canonical schema
- implement raw ingestion
- canonicalize SimBench and Optimise Prime WS2 core tables
- canonicalize first UKPN tables:
  - grid/primary sites,
  - secondary sites,
  - transformers,
  - smart-meter feeder data
- implement depot-to-UKPN candidate assignment v1
- implement SimBench archetype selection v1

**Self-critique:** This is aggressive but feasible if data access is unblocked.

## First 60 days

- implement time harmonization layer
- implement depot EV and building load aggregates
- implement non-EV load allocation
- implement solver injection builder
- run first AC PF scenarios
- create first validation notebook
- create uncertainty sensitivity runs

**Self-critique:** The true risk here is underestimating the matching and calibration workload.

## First 90 days

- implement rule-based repair
- harden scenario registry
- add dashboard/API output tables
- refine archetype matching
- create benchmark-vs-context comparison study
- document claim boundaries for publications and demos

**Self-critique:** By this point, the twin should already be useful even if it is not yet exact-feeder native.

---

## 18. Final recommendation

The best implementation path is:

1. **Keep SimBench as the electrical execution backbone**
2. **Use Optimise Prime WS2 as the real depot/EV behavior layer**
3. **Use UKPN as the context and calibration layer**
4. **Make the bridge layer explicit**
5. **Run authoritative AC PF on the hybridized SimBench network**
6. **Validate against UKPN aggregates**
7. **Only then decide whether deeper UKPN-native migration is justified**

This is the most defensible architecture because it is:

- technically feasible,
- scientifically honest,
- extendable,
- and aligned with the actual strengths and weaknesses of the available data.

---

## 19. References and evidence base for this plan

### Project documents already in scope
- `report.md` from the working project dossier
- `202302_OP_Deliverables_D6_Dataset_Guidance_V4.pdf`

### Public source pages used to keep the plan current
- SimBench official site and downloads
- UKPN Optimise Prime dataset page
- UKPN LTDS CIM dataset page
- UKPN Grid and Primary Sites dataset page
- UKPN Secondary Sites dataset page
- UKPN Secondary Site Transformers dataset page
- UKPN Smart Meter Consumption - LV Feeder dataset page
- UKPN Grid Transformer Power Flow Historic Half Hourly / Monthly dataset pages
- pandapower power-flow and time-series documentation
- SMART-DS official NREL page
- DiTTo official repository / documentation
- OpenDSS official documentation

### Evidence boundary reminder

This plan is intentionally written to stay on the correct side of the evidence boundary:
- it assumes public and currently known source structures,
- it does not invent non-public topology,
- it explicitly marks where bridge tables or manual review are required,
- and it avoids claiming a true exact feeder twin until the missing path data is available.

---


## 20. Current source-status snapshot used for planning

This section is not the core architecture. It is here so the implementation plan is tied to the practical access reality at the time of writing.

### 20.1 SimBench
- Public benchmark dataset family
- Public download area available
- Appropriate as the current solver-ready benchmark backbone

### 20.2 Optimise Prime
- Public dataset page available on the UKPN portal
- Public release focuses heavily on trial data, especially WS2 depot-trial structure
- Appropriate as the EV/depot behavior layer

### 20.3 UKPN LTDS CIM
- Current page identifies the dataset as **Shared**
- Very important strategic upgrade path
- Should be treated as an enhancement path, not a guaranteed MVP dependency

### 20.4 UKPN smart-meter feeder/substation datasets
- Current public sample and schema pages exist
- Historical full data may require using the attached storage instructions and/or portal login
- Strong for calibration and context, not for claiming node-level truth

### 20.5 UKPN operational transformer flow datasets
- Available through portal pages
- Strong for calibration and operational context
- Need crosswalk handling and careful interpretation because directionality and redaction issues are documented by UKPN

---

## 21. Public URLs used for the current-source snapshot

- SimBench home: https://simbench.de/en/
- SimBench downloads: https://simbench.de/en/download/datasets/
- UKPN Optimise Prime: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-optimise-prime/
- UKPN LTDS CIM: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-ltds-cim/
- UKPN Grid and Primary Sites: https://ukpowernetworks.opendatasoft.com/explore/dataset/grid-and-primary-sites/
- UKPN Secondary Sites: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-secondary-sites/
- UKPN Secondary Site Transformers: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-secondary-site-transformers/
- UKPN Primary Site Transformers: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-primary-transformers/
- UKPN Smart Meter Consumption - LV Feeder: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-smart-meter-consumption-lv-feeder/
- UKPN Smart Meter Consumption - Substation: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-smart-meter-consumption-substation/
- UKPN Grid Transformer Power Flow Historic Half Hourly: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-grid-transformer-operational-data-half-hourly/
- UKPN Grid Transformer Power Flow Historic Monthly: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-grid-transformer-operational-data-monthly/
- pandapower power-flow docs: https://pandapower.readthedocs.io/en/stable/powerflow/run.html
- pandapower time-series docs: https://pandapower.readthedocs.io/en/latest/timeseries/run_function.html
- SMART-DS official page: https://www.nrel.gov/grid/smart-ds
- DiTTo repository: https://github.com/NREL/ditto
- OpenDSS documentation: https://opendss.epri.com/opendss_documentation.html
