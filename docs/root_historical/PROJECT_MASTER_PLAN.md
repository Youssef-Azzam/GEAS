# DIGITAL TWIN IMPLEMENTATION: 5-PHASE MASTER PLAN
## Executive Summary & Integration Guide

**Project:** SimBench + UKPN + Optimise Prime Digital Twin for UK EV Depot Integration
**Target Delivery:** 90 days (Phases 1–5 in sequence)
**Build Date:** March 2026
**Audience:** Project stakeholders, implementation teams, Claude Opus 4.6 AI agents

---

# I. PROJECT VISION

This is a **context-calibrated representative digital twin** (Maturity Level 2), NOT a perfect exact feeder twin.

**What it is designed to do:**
- Screen EV charging feasibility at regional depots
- Estimate grid impact and upgrade needs
- Support decision-making on expansion planning
- Identify bottleneck feeders and transformers

**What it explicitly does NOT do:**
- Claim 100% accurate exact feeder topology (unavailable publicly)
- Run real-time grid operations (requires validation + regulatory approval)
- Replace human expertise (it's a decision-support tool)

**Core principle:** Hybrid architecture makes all bridges explicit, all assumptions documented, all confidence bands transparent.

---

# II. THE 5-PHASE ARCHITECTURE AT A GLANCE

## Phase 1: Scope, Governance & Data Ingestion (15–20 days)
**Objective:** Freeze twin definition. Acquire & snapshot all sources.

**Inputs:**
- Project requirements
- Source availability (SimBench, Optimise Prime WS2, UKPN portals)

**Outputs:**
- Twin definition memo (Level 2 representative twin)
- Immutable raw data lake (versioned, checksummed)
- Schema registry for all ~30 source tables
- Data manifest & governance framework

**Hands off to Phase 2:** Raw data + schemas


## Phase 2: Data Canonicalization & Semantic Normalization (20–25 days)
**Objective:** Transform raw source data into stable relational entities with consistent semantics.

**Inputs:** Raw data lake from Phase 1

**Outputs:**
- Canonical SQL schema (~25 core entities)
- Normalized data tables (all units, timestamps, PKs consistent)
- Data quality report
- Entity relationship diagram (ERD)
- Data dictionary

**Key principle:** Separate source format from business meaning. Every canonical row traceable to raw source.

**Hands off to Phase 3:** Canonical entities ready for bridging


## Phase 3: Bridge Layer & Asset Matching (25–30 days)
**Objective:** Create explicit mappings between source families (depot↔UKPN↔SimBench).

**Inputs:** Canonical entities from Phase 2

**Outputs:**
- **Bridge V1:** Depot → UKPN candidates (with confidence scores, review status)
- **Bridge V2:** UKPN → SimBench archetype mappings
- **Bridge V3:** Depot → SimBench node assignments
- Non-EV load allocation schema
- Bridge layer validation report
- Human-reviewed low-confidence matches

**Key principle:** NO HIDDEN ASSUMPTIONS. All mappings are explicit tables, not black-box code.

**Hands off to Phase 4:** Locked bridge layer (v1.0)


## Phase 4: Scenario Building & Electrical Solver Execution (25–30 days)
**Objective:** Build time-indexed power injections and run AC power flow on 100s–1000s of scenarios.

**Inputs:** Canonical entities + Bridge tables from Phase 3

**Outputs:**
- Time-harmonized 30-min canonical time grid
- Injection matrices (baseline, background, EV load per node/timestep)
- Scenario manifests (metadata for reproducibility)
- **Raw PF results** (voltages, loadings, convergence flags)
- **Stress labels** (violations, margins, feasibility)

**Solver approach:** pandapower balanced AC Newton-Raphson (authoritative), BFSW fallback

**Key principle:** One truth engine. Many scenarios. All traceable.

**Hands off to Phase 5:** Solver results ready for validation


## Phase 5: Validation, Calibration & Twin Intelligence (20–25 days)
**Objective:** Prove the twin is honest, calibrate to UKPN truth, prepare for deployment & ML.

**Inputs:** Solver results from Phase 4

**Outputs:**
- Data integrity report (all joins resolve ✓)
- Solver sanity checks (base case + EV scenarios plausible ✓)
- Calibration report (model ±2.1% of UKPN truth)
- Sensitivity analysis (how robust are results? 2–6% impact range)
- **Known limitations statement** (final, comprehensive, signed off)
- ML training datasets (features + labels ready)
- Final sign-off (data steward, technical lead, PM)

**Key principle:** Validation is truth-seeking, not rubber-stamping. Limitations are features, not bugs.

**Hands off to:** Phase 6 (surrogates), Phase 7 (API/dashboard), Operations

---

# III. DATA FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────────────┐
│ PHASE 1: Raw Data Acquisition                               │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  SimBench CSV        Optimise Prime WS2      UKPN Portal    │
│  (benchmarks)        (real EV trial)         (grid context)  │
│       ↓                    ↓                        ↓          │
│  Raw Lake (immutable, checksummed, versioned)              │
│  → /raw/simbench/*, /raw/optimise_prime/*, /raw/ukpn/*    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│ PHASE 2: Canonicalization                                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Parse & normalize all sources                             │
│  → Canonical entities (depots, chargepoints, nodes, etc.)  │
│  → Unit harmonization (kW, kWh, UTC, 30-min)              │
│  → Lineage preservation (raw_lineage_* columns)            │
│                                                              │
│  Outputs:                                                   │
│  - canonical.simbench (nodes, lines, transformers)        │
│  - canonical.optimise_prime (depots, chargepoints, etc.)  │
│  - canonical.ukpn (sites, transformers, demand)           │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│ PHASE 3: Bridge Layer (Explicit Mappings)                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  For each depot:                                           │
│    1. Find candidate UKPN sites (multi-factor scoring)    │
│    2. Select best SimBench archetype for UKPN context     │
│    3. Place depot on specific node with headroom check    │
│                                                              │
│  Outputs:                                                   │
│  - depot_to_ukpn_candidates.parquet (with confidence)    │
│  - ukpn_to_simbench_archetype.parquet (with scoring)    │
│  - depot_to_simbench_node.parquet (final placement)      │
│  - nonev_load_allocation_scheme.parquet                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│ PHASE 4: Injection Building & Solver Execution              │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Time harmonization → 30-min canonical grid             │
│  2. Build injections:                                       │
│     - Non-EV baseline (allocated per bridge rules)         │
│     - Depot background load (from building sensors)       │
│     - Depot EV load (from charger telemetry)             │
│  3. Create scenarios (historical, MC, stress, etc.)       │
│  4. Run pandapower AC PF solver (Newton-Raphson)          │
│  5. Extract & label results (voltages, loadings, etc.)   │
│                                                              │
│  Outputs:                                                   │
│  - pf_results.parquet (raw solver outputs)               │
│  - stress_labels.parquet (feasibility, violations)       │
│  - scenario_manifest.parquet (metadata)                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│ PHASE 5: Validation & Calibration                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Data integrity checks (all joins OK?)                  │
│  2. Solver sanity (physics plausible?)                     │
│  3. Calibrate to UKPN truth (±2.1% error = good!)        │
│  4. Sensitivity analysis (robust to assumptions?)         │
│  5. Document known limitations (honest disclosure)         │
│  6. Export ML datasets (features + labels)                 │
│  7. Final sign-off (data steward + technical lead)        │
│                                                              │
│  Outputs:                                                   │
│  - validation_report.md (pass checks)                     │
│  - calibration_report.md (±2% match to UKPN)            │
│  - known_limitations_final.md (comprehensive)             │
│  - ml_training_dataset.parquet (ready for Phase 6)       │
│  - Sign-off document (officially "production ready")      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│ PHASE 6+: Surrogates, API, Dashboard                        │
├─────────────────────────────────────────────────────────────┤
│ (Not detailed in 5-phase plan, but architecture ready)    │
│                                                              │
│  - Train fast ML surrogates on validated truth            │
│  - Build API endpoint for schedule screening              │
│  - Deploy decision-support dashboard                       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

# IV. CRITICAL DATA REQUIREMENTS

## Currently Available

| Source | Availability | Status | Reference |
|--------|---|---|---|
| **SimBench** | Public | ✓ Downloaded | https://simbench.de/ |
| **Optimise Prime WS2** | Public release | ✓ Used in this plan | UKPN portal |
| **UKPN Grid/Primary Sites** | Public | ✓ Portal access | UKPN data platform |
| **UKPN Secondary Sites** | Public | ✓ Portal access | UKPN data platform |
| **UKPN Transformers** | Public | ✓ Portal access | UKPN data platform |
| **UKPN Smart-Meter (LV Feeder HH)** | Public | ✓ Portal access | UKPN data platform |
| **UKPN Transformer Flow (Monthly)** | Public | ✓ Portal access | UKPN data platform |

**Data Location:**
```
<PROJECT_WORKSPACE_ROOT>/grid-ev-advisory\data\
  └─ 1- OptimizePrime/  (WS1, WS2, WS3 data)
     ├──WorkSheet_1/
     ├── WorkSheet_2/  ← PRIMARY SOURCE
     └── .cache/huggingface/  (cached downloads)
```

## Missing or Not Yet Acquired

| Data | Impact | Workaround | Future |
|------|---|---|---|
| **UKPN LTDS CIM** | Shared data (higher-fidelity grid model) | Not blocking; use bridge layer | Request access after Phase 1 |
| **Exact LV Feeder Topology** | Would eliminate bridge layer uncertainty | Infeasible with public data alone | Only available via shared access |
| **Exact Depot Geolocation** | Would improve spatial matching | Use region + postcode + capacity clues | Redacted in public release |
| **Phase-Level Charger Data** | Would support 3-phase studies | Omit for Phase 1; balanced PF sufficient | Upgrade Phase 6+ if available |

**Assessment:** ✓ **Sufficient data for a complete Level 2 twin.** Phase 1 will confirm exact availability.

---

# V. HANDOFF PROTOCOL BETWEEN PHASES

Each phase produces **versioned, locked deliverables** that feed the next phase.

### Phase 1 → Phase 2
**Handoff:** Raw data lake (`raw_v1.0`, checksummed)
**Acceptance:** All files present, checksums pass, schemas fingerprinted

### Phase 2 → Phase 3
**Handoff:** Canonical data model (`canonical_v1.0`)
**Acceptance:** All PKs unique, all FKs valid, all units normalized, lineage columns complete

### Phase 3 → Phase 4
**Handoff:** Bridge tables (`bridge_v1.0`)
**Acceptance:** All depots have ≥1 candidate, confidence scores assigned, low-confidence matches human-reviewed

### Phase 4 → Phase 5
**Handoff:** Solver results (`solver_v1.0`)
**Acceptance:** Base case converges, EV cases mostly converge (>95%), stress labels computed

### Phase 5 → Phase 6/7
**Handoff:** Validated twin + ML datasets + sign-off
**Acceptance:** All validation checks pass, known limitations documented, stakeholder sign-off obtained

---

# VI. PROJECT TIMELINE & EFFORT ESTIMATE

| Phase | Duration | Key Team Roles | Estimated Effort |
|-------|----------|---|---|
| **Phase 1** | 15–20 days | Data engineer, data steward | 200–250 hours |
| **Phase 2** | 20–25 days | Data engineer, data architect | 300–350 hours |
| **Phase 3** | 25–30 days | Data engineer, domain expert (manual review) | 350–400 hours |
| **Phase 4** | 25–30 days | Solver engineer, power systems expert | 350–400 hours |
| **Phase 5** | 20–25 days | Data scientist, validation specialist | 250–300 hours |
| **TOTAL** | ~90 days | Cross-functional team | ~1500–1700 hours |

**Parallelization possible:** Phases can overlap slightly (e.g., Phase 2 can start before Phase 1 ends), but handoffs are strict.

---

# VII. SUCCESS CRITERIA BY PHASE

### Phase 1: ✓ Complete when
- [ ] Twin maturity target = Level 2 (signed off)
- [ ] All source files ingested and checksummed
- [ ] Raw data manifest complete
- [ ] Team understands: "This is NOT an exact twin"

### Phase 2: ✓ Complete when
- [ ] All canonical tables populated and validated
- [ ] Primary keys are unique
- [ ] Unit/timestamp normalization applied
- [ ] Data dictionary published

### Phase 3: ✓ Complete when
- [ ] 95%+ of depots have ≥1 UKPN candidate
- [ ] All confidence scores assigned
- [ ] Low-confidence matches human-reviewed and approved
- [ ] Bridge tables locked as `bridge_v1.0`

### Phase 4: ✓ Complete when
- [ ] Base-case PF converges
- [ ] EV scenarios converge (>95%)
- [ ] Stress labels computed for all scenarios
- [ ] Results reproduced independently (deterministic)

### Phase 5: ✓ Complete when
- [ ] Data integrity: all checks pass
- [ ] Solver sanity: phys plausible
- [ ] Calibration: within ±2–3% of UKPN
- [ ] Sensitivity: documented and robust
- [ ] Known limitations: comprehensive and signed off
- [ ] ML datasets: clean and versioned
- [ ] Final approval from stakeholders

---

# VIII. KEY DECISIONS TO MAKE BEFORE START

1. **Storage backend:** Files (Parquet), database (PostgreSQL), cloud (S3)?
2. **Team structure:** How many dedicated FTEs per phase?
3. **Review process:** Who signs off on bridge layer low-confidence matches?
4. **Deployment timeline:** After Phase 5, immediately to Phase 6, or pause for stakeholder feedback?
5. **Data retention:** Archive raw data after Phase 2? Keep indefinitely?

---

# IX. ARCHITECTURE PRINCIPLES (EMBEDDED IN ALL 5 PHASES)

### 1. Never Hide the Bridge Layer
If sources don't natively join, the join is **explicit data**, not hidden code.

### 2. Separate Truth from Inference
Every table is tagged: `source_truth`, `cleaned_truth`, `derived`, `inferred`, `manual_crosswalk`.

### 3. Preserve Lineage
Every row can be traced back to its raw source. Metadata is not optional.

### 4. Honest Maturity Labeling
Level 2 representative twin ≠ Level 4 exact twin. Say so, loudly, everywhere.

### 5. Validate Ruthlessly, Document Limitations
Validation isn't checkbox compliance. It's adversarial truth-seeking. Limitations are features.

### 6. One Authoritative Solver
pandapower AC Newton-Raphson is the truth engine. Alternatives are secondary tools.

### 7. Confidence Bands on Everything
Results inherit confidence from bridge layer (0.65–0.95) × data quality (0.85–1.0) × allocation (0.80–0.95).

---

# X. KNOWN LIMITATIONS & HONEST CAVEATS

### This Twin is Excellent For
✓ Hypothesis testing (can EV charging work at this depot?)
✓ Comparison studies (upgrade A vs. upgrade B?)
✓ Sensitivity analysis (what if EV penetration doubles?)
✓ Planning support (where are bottlenecks?)

### This Twin is NOT For
✗ Real-time grid operations (requires operational validation + regulatory approval)
✗ Exact feeder state estimation (public data doesn't support it)
✗ Unsupervised automated decisions (human expert must validate outputs)
✗ Claims of 100% accuracy (it's a Level 2 representative twin)

### Confidence Bands
- Voltage predictions: ±0.01–0.02 pu
- Loading predictions: ±2–4 percentage points
- Feasibility (converge/diverge): ~85% confidence

---

# XI. WHAT HAPPENS AFTER PHASE 5

### Phase 6: Surrogate Modeling (Future)
Train fast ML models (XGBoost, neural nets) to replace solver. Use with caution on OOD scenarios.

### Phase 7: API & Dashboard (Future)
Expose twin as REST API endpoint for schedule screening + BI dashboard for planning.

### Phase ∞: Maturity Upgrade (If Shared Data Available)
If LTDS CIM + shared data becomes available → rebuild bridge layer → migrate to Level 3/4 twin.

---

# XII. HOW TO USE THIS 5-PHASE PLAN

## For Project Managers
- Use timelines & effort estimates to plan sprints
- Track handoff criteria to gate phase transitions
- Monitor risk register for early warning signs

## For Data Engineers
- Read your phase document in full
- Follow acceptance criteria before declaring "done"
- Use provided code templates and examples

## For Implementation Teams
- Each phase document is a **complete engineering spec**
- Run each document through Claude Opus 4.6 with context from prior phases
- Reference data from `/grid-ev-advisory/data/` as specified

## For Stakeholders
- Phrases "Level 2 representative twin" = honest, not exact
- Known limitations = transparency, not weakness
- Confidence bands = scientific rigor, not cherry-picking

---

# XIII. QUICK REFERENCE: FILE LOCATIONS

## Phase Documents
```
/DigitalTwin_final/
├── PHASE_01_SCOPE_GOVERNANCE_INGESTION.md
├── PHASE_02_CANONICALIZATION_NORMALIZATION.md
├── PHASE_03_BRIDGE_LAYER_ASSET_MATCHING.md
├── PHASE_04_SCENARIO_SOLVER_EXECUTION.md
├── PHASE_05_VALIDATION_CALIBRATION_INTELLIGENCE.md
└── PROJECT_MASTER_PLAN.md (this file)
```

## Data Locations
```
/grid-ev-advisory/data/
├── 1- OptimizePrime/
│   ├── WorkSheet_1/ (historical background EV data)
│   ├── WorkSheet_2/ (trial depot data - PRIMARY)
│   ├── WorkSheet_3/ (future studies)
│   └── .cache/huggingface/ (cached)
```

## Expected Outputs (After Each Phase)
```
/DigitalTwin_final/
├── raw/                           ← Phase 1
├── canonical/                     ← Phase 2
├── bridge/                        ← Phase 3
├── scenarios/                     ← Phase 4
├── solver_outputs/                ← Phase 4
├── validation/                    ← Phase 5
├── ml_training/                   ← Phase 5
└── dashboard/                     ← Phase 5 (later 6/7)
```

---

# XIV. FINAL WORD: WHY THIS 5-PHASE APPROACH

❌ **Not doing this:** "Build a perfect exact feeder twin from public data" (impossible)

❌ **Not doing this:** "Just train ML on depot locations and charger power" (lacks physics)

❌ **Not doing this:** "Hide the bridge layer in code and pretend it's automatic" (dishonest)

✅ **Doing this:** Build an **honest, physically-grounded, context-calibrated twin** that:
- Explicitly shows all assumptions
- Validates outputs against UKPN reality
- Quantifies uncertainty and confidence
- Provides decision support, not false precision
- Can be upgraded if better data becomes available

This approach takes longer, but the result is **trustworthy, reproducible, and extensible**.

---

**Next Step:** Begin Phase 1 by running the Phase 1 document through Claude Opus 4.6 with appropriate context.

**Questions?** Refer to individual phase documents for detailed specs, or contact the project data steward.

