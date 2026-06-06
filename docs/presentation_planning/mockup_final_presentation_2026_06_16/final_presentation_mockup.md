# Final Presentation Mockup

This file is a generation-ready mockup for the final presentation. It includes the light visual style, exact slide text, visual intent, and generated asset paths.

## Style System

- Background: `#F8FAFC`
- Main surface: `#FFFFFF`
- Text: `#102033`
- Muted text: `#64748B`
- Grid cyan: `#38BDF8`
- Safe green: `#22C55E`
- Near yellow: `#EAB308`
- Violation red: `#EF4444`
- Accent purple: `#8B5CF6`

Design direction: light background, dashboard-compatible cyan/green/yellow/red semantics, rounded evidence cards, clean grid lines, and dense but readable technical content.

## Generated Assets

- `architecture_overview`: `assets\architecture_overview.png`
- `class_balance`: `assets\class_balance_before_after.png`
- `model_safety`: `assets\model_safety_false_safe.png`
- `opf_canary`: `assets\opf_canary_progression.png`
- `temporal_sequence`: `assets\temporal_sequence_48_steps.png`
- `api_counter_offer`: `assets\api_counter_offer_flow.png`
- `testing_pyramid`: `assets\testing_validation_pyramid.png`

## Slides

### Slide 01 -- Smart Grid Optimization for Demand Response with EV Load Integration

**Layout:** `title`

**Subtitle:** Grid EV Advisory Digital Twin with Physics-Labeled Temporal Surrogates and OPF-Aware Counter-Offers

**Exact on-slide content:**

- Presented by: Raya El Said and Youssef Azzam
- Supervised by: Dr. Samer Ibrahim

**Visual direction:** Light title page with subtle feeder lines and EV/grid nodes.

### Slide 02 -- Presentation Roadmap

**Layout:** `agenda`

**Exact on-slide content:**

- Problem and motivation
- Aim and objectives
- Literature and design basis
- System architecture and methodology
- Data lake, PF/OPF labels, and temporal surrogate
- Runtime advisory API, dashboard, testing, and results
- Cost, timetable, limitations, and conclusion

**Visual direction:** Numbered agenda grid.

### Slide 03 -- EV Charging Schedules Can Be Operationally Valid but Electrically Unsafe

**Layout:** `split`

**Exact on-slide content:**

- EV aggregators optimize users, stations, energy demand, and timing.
- Distribution grids are constrained by voltage, line loading, transformer loading, and feasibility margins.
- A schedule can be good for users and still unsafe for the feeder.
- The project translates EV charging intent into grid-side risk and actionable constraints.

**Visual direction:** Two-column EV-side vs grid-side translation gap.

### Slide 04 -- The Speed-Safety-Trust Trade-Off

**Layout:** `concept`

**Exact on-slide content:**

- AC-PF/OPF gives physical meaning but is too slow for broad interactive scenario screening.
- Pure AI is fast but unsafe if it returns confident false-safe decisions.
- Operators need margins, reasons, counter-offers, and audit records.
- The system combines physics labels, temporal surrogates, UQ/OOD gates, OPF repair labels, and dashboard explanations.

**Visual direction:** Triangle: speed, physical validity, explainability.

### Slide 05 -- Project Aim

**Layout:** `statement`

**Exact on-slide content:**

- Design, implement, and evaluate a grid-side advisory digital twin.
- Input: a 48-step EV/load schedule for an area or station context.
- Output: grid-risk class, voltage/loading predictions, UQ/OOD flags, reasons, and counter-offer constraints.
- Scope: decision support and advisory evidence, not automatic utility dispatch.

**Visual direction:** Input -> Grid advisory -> Evidence-backed response.

### Slide 06 -- Measurable Project Objectives

**Layout:** `tiles`

**Exact on-slide content:**

- Build a V3 all48 data lake from representative LV grid scenarios.
- Generate AC-PF labels for voltages, loading, transformer stress, and risk classes.
- Create a primary-class-balanced training dataset for SAFE / NEAR / VIOLATION.
- Train static and temporal surrogate models for PF response.
- Implement OPF-aware label workflow for schedule repair.
- Add UQ, OOD, policy, and physics gates.
- Expose typed runtime API and operator dashboard.
- Keep audit, version metadata, and reproducibility as first-class outputs.

**Visual direction:** 2x4 objective tile layout.

### Slide 07 -- Application Context: Grid Operator and EV Aggregator

**Layout:** `stakeholder`

**Exact on-slide content:**

- Grid operator: safe voltage/loading operation, escalation, and traceability.
- EV aggregator: schedule approval, constraints, and counter-offers.
- Dashboard operator: readable evidence rather than raw model internals.
- EV-side optimizer: consumes grid constraints through the API boundary.

**Visual direction:** Stakeholder map: EV Aggregator -> Advisory API -> Grid Digital Twin -> Operator Dashboard.

### Slide 08 -- Research Basis Behind the Design

**Layout:** `matrix`

**Exact on-slide content:**

- AC-PF/OPF semantics: pandapower and MATPOWER.
- Radial branch-flow SOCP: Farivar-Low and Gan-Low.
- Grid-constrained EV charging: Sundstrom-Binding style controllable-load formulation.
- Temporal GNNs: DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM.
- Safety controls: conformal prediction, OOD detection, policy gating.

**Visual direction:** Research -> Implementation choice matrix.

### Slide 09 -- End-to-End Grid EV Advisory Digital Twin

**Layout:** `image`

**Exact on-slide content:**

- Offline layer: scenario factory, AC-PF labels, OPF repair labels.
- Model layer: static/temporal checkpoints, manifests, model cards.
- Runtime layer: API, feature builder, model registry, gates, counter-offer, audit.
- Dashboard/API boundary: operator evidence and EV-side constraints.

**Visual direction:** Generated architecture overview diagram.

**Generated visual asset:** `assets/architecture_overview.png`

![architecture_overview](assets/architecture_overview.png)

### Slide 10 -- Data Lake: From Raw Roots to Trainable Scenarios

**Layout:** `numbers`

**Exact on-slide content:**

- Primary source: V3 empirical balanced all48 plus older V3 where needed for primary-class balance.
- Required files: scenario manifest, injection timeseries, PF node/edge labels, electrical nodes/edges.
- A sequence is one complete 48-step trajectory for one root, area, and scenario.
- Accepted static rows: 55,755.
- Accepted temporal sequences: 62,826.
- Classification pool rows: 113,540.

**Visual direction:** Data pipeline from roots to sequences.

### Slide 11 -- Balancing the Dataset Around Grid Risk

**Layout:** `image`

**Exact on-slide content:**

- Random sampling produced too many easy/safe cases.
- Boundary, near, violation, public-EV, fleet, and diagnostic scenarios were targeted.
- Final temporal dataset is primary-class balanced: SAFE / NEAR / VIOLATION = 33.3% each.
- INFEASIBLE is preserved as status evidence, not regression target.
- Subclasses remain diagnostic metadata, not guaranteed balanced classes.

**Visual direction:** Before/after class balance chart.

**Generated visual asset:** `assets/class_balance_before_after.png`

![class_balance](assets/class_balance_before_after.png)

### Slide 12 -- AC-PF Labels: The Physical Ground Truth

**Layout:** `diagram`

**Exact on-slide content:**

- AC power flow generates node voltage, edge loading, transformer loading, and stress labels.
- Labels supervise the PF surrogate and define safety/risk classes.
- Solved PF labels are never leaked into runtime input features.
- The model learns from physical outcomes rather than guessing safety from schedule shape alone.

**Visual direction:** Feeder diagram with voltage/loading labels.

### Slide 13 -- OPF-Aware Repair Labels: Radial SOCP + AC-PF Validation

**Layout:** `image`

**Exact on-slide content:**

- Older opf_shift remains a heuristic baseline.
- Final opf_ac_ev uses single-step pandapower AC OPF evidence and all48 radial branch-flow SOCP repair labels.
- Accepted labels require topology eligibility, solver success, SOCP tightness, energy accounting, and post-control AC-PF validation.
- Failures are preserved as auditable statuses, not hidden.

**Visual direction:** OPF progression chart plus repair loop in final PPTX.

**Generated visual asset:** `assets/opf_canary_progression.png`

![opf_canary](assets/opf_canary_progression.png)

### Slide 14 -- Methodology: Build Truth, Train Surrogate, Gate Decisions

**Layout:** `process`

**Exact on-slide content:**

- Truth generation: scenario factory plus AC-PF/OPF labels.
- Surrogate learning: temporal GNN predicts 48-step physical response.
- Runtime advisory: UQ/OOD/policy gates decide OK, CAUTIOUS, REJECT, or counter-offer.

**Visual direction:** Three-lane methodology workflow.

### Slide 15 -- Temporal PF Surrogate: 48-Step Schedule to 48-Step Grid Response

**Layout:** `image`

**Exact on-slide content:**

- Input: proposed 48-step injections/schedules.
- Output: predicted 48-step voltage, line loading, transformer loading, and stress/risk class.
- Area-held-out split prevents geography leakage.
- Benchmarked models include statistical baselines, GConvGRU/T-GCN, and EdgeTemporalPFNet.

**Visual direction:** Generated 48-step sequence diagram.

**Generated visual asset:** `assets/temporal_sequence_48_steps.png`

![temporal_sequence](assets/temporal_sequence_48_steps.png)

### Slide 16 -- Model Results: Accuracy Is Not Enough

**Layout:** `image`

**Exact on-slide content:**

- EdgeTemporalPFNet: voltage MAE 0.0099, line MAE 6.2354, macro F1 0.4979, violation recall 0.6981, false-safe 0.3012.
- GConvGRU/T-GCN: voltage MAE 0.0109, line MAE 5.2507, macro F1 0.4917, violation recall 0.6598, false-safe 0.3206.
- Persistence and time-index mean baselines have false-safe rate 1.0 and are unsafe for approval.
- Temporal GNNs are useful, but raw model output still requires gates.

**Visual direction:** Generated false-safe and violation-recall chart.

**Generated visual asset:** `assets/model_safety_false_safe.png`

![model_safety](assets/model_safety_false_safe.png)

### Slide 17 -- Safety Gates Prevent Confident Unsafe Approvals

**Layout:** `flow`

**Exact on-slide content:**

- UQ: prediction intervals for voltage/loading.
- OOD: high EV concentration, unusual topology, unfamiliar schedule shape.
- Physics gate: checks predicted/evidence fields against hard constraints.
- Policy engine maps evidence to OK / CAUTIOUS / REJECT.
- Counter-offer engine returns actionable schedule constraints.

**Visual direction:** Model prediction -> UQ -> OOD -> physics -> policy -> verdict.

### Slide 18 -- Runtime API: The Contract Between EV Side and Grid Side

**Layout:** `image`

**Exact on-slide content:**

- EV-side submits area/station context, 48-step schedule, energy request, and metadata.
- Grid-side returns verdict, risk, UQ/OOD flags, binding constraints, counter-offer, audit ID, and version metadata.
- The API exposes grid constraints to EV-side optimization without directly dispatching chargers.

**Visual direction:** Generated runtime API flow.

**Generated visual asset:** `assets/api_counter_offer_flow.png`

![api_counter_offer](assets/api_counter_offer_flow.png)

### Slide 19 -- From Rejection to Actionable Counter-Offer

**Layout:** `comparison`

**Exact on-slide content:**

- Opaque output: Reject this schedule.
- Useful output: thermal headroom, voltage risk, affected window, allowed power envelope, and reevaluation path.
- Counter-offers are advisory envelopes, not direct dispatch commands.
- EV-side optimizer can adapt schedules using returned constraints.

**Visual direction:** Original schedule vs counter-offer envelope.

### Slide 20 -- Dashboard: Evidence for Operators, Not Raw Model Output

**Layout:** `dashboard`

**Exact on-slide content:**

- Role views: Grid Operator, EV Operator, Admin.
- Shows topology, station/PCC trace, scenario replay, advisory verdicts, source-status chips, audit IDs, and OPF status.
- Missing data is labeled unavailable or partial, not silently shown as zero.
- Station views are advisory/source-trace views unless a normalized session ledger is included.

**Visual direction:** Dashboard screenshot or dashboard-inspired layout.

### Slide 21 -- System Specifications and Data Contracts

**Layout:** `table`

**Exact on-slide content:**

- Horizon: 48 half-hour timesteps.
- Inputs: static node/edge electrical features; base P/Q, EV P/Q, total P/Q.
- Targets: node voltage, edge loading, graph stress, class/risk, OPF repair labels.
- Split: area-held-out.
- Versioning: data, model, OPF contract, API schema, run timestamp.

**Visual direction:** Contract table with input, target, version columns.

### Slide 22 -- Testing and Validation Strategy

**Layout:** `image`

**Exact on-slide content:**

- Data tests: required files, complete 48-step sequences, schema consistency, leakage prevention.
- Model tests: baseline comparison, area-held-out metrics, false-safe and violation recall.
- OPF tests: contract validation, topology eligibility, SOCP tightness, post-AC-PF validation.
- Runtime/dashboard tests: schema, gates, counter-offer, audit, role views, source labels.

**Visual direction:** Generated validation pyramid.

**Generated visual asset:** `assets/testing_validation_pyramid.png`

![testing_pyramid](assets/testing_validation_pyramid.png)

### Slide 23 -- Evaluation Snapshot

**Layout:** `cards`

**Exact on-slide content:**

- 62,826 accepted temporal sequences.
- 55,755 accepted static rows.
- SAFE/NEAR/VIOLATION temporal balance: 33.3% each.
- EdgeTemporalPFNet measured false-safe: 0.3012.
- GConvGRU measured line MAE: 5.2507.
- Filtered OPF canary: 80% valid regression labels in 20-row evidence batch.

**Visual direction:** Four to six evidence cards with measured/canary labels.

### Slide 24 -- Main Contributions

**Layout:** `cards`

**Exact on-slide content:**

- Grid-side EV advisory architecture connecting schedules to feeder physics.
- V3 all48 physics-labeled dataset with primary-class balancing.
- Temporal PF surrogate benchmark for 48-to-48 schedule evaluation.
- Safety-aware evaluation using false-safe rate, violation recall, and UQ/OOD gates.
- OPF AC-EV repair label contract using radial SOCP and post-AC-PF validation.
- Runtime advisory API and role-aware dashboard with source-status semantics.

**Visual direction:** 2x3 contribution card grid.

### Slide 25 -- Cost and Resource Analysis

**Layout:** `table`

**Exact on-slide content:**

- Local workstation compute: cache building, analysis, model training.
- Distributed CPU sessions: scenario generation and OPF labeling.
- Storage: V3 datasets, temporal cache, checkpoints, dashboard artifacts.
- Open-source software stack reduces licensing cost but increases engineering and data-management effort.

**Visual direction:** Cost category table.

### Slide 26 -- Timetable and Work Plan

**Layout:** `timeline`

**Exact on-slide content:**

- Problem definition and architecture.
- Scenario factory and AC-PF labeling.
- Data lake, cleaning, balancing, and manifests.
- Static and temporal surrogate notebooks.
- OPF AC-EV repair workflow.
- Runtime advisory API.
- Dashboard and role-based evidence UI.
- Final evaluation, thesis, and presentation.

**Visual direction:** Horizontal Gantt-style timeline.

### Slide 27 -- Limitations and How We Addressed Them

**Layout:** `table`

**Exact on-slide content:**

- Subclass balance is not perfect -> use primary-class balance and retain subclass diagnostics.
- Temporal models have false-safe risk -> use UQ/OOD/policy gates.
- Radial SOCP is a relaxation -> use tightness checks and post-AC-PF validation.
- Some topologies are not applicable -> preserve auditable status taxonomy.
- EV-side RL is separate -> integrate through typed API boundary.

**Visual direction:** Challenge-to-mitigation table.

### Slide 28 -- What the System Does and Does Not Claim

**Layout:** `does_does_not`

**Exact on-slide content:**

- Does: evaluate EV schedules against grid constraints.
- Does: predict voltage/loading risk and provide conservative verdicts.
- Does: return counter-offers, audit IDs, and version metadata.
- Does not: directly dispatch chargers or replace the grid operator.
- Does not: claim globally exact nonlinear AC OPF for every schedule.
- Does not: use solved labels as runtime inputs or claim subclass-perfect balance.

**Visual direction:** Two-column does/does-not table.

### Slide 29 -- Conclusion

**Layout:** `summary`

**Exact on-slide content:**

- The project turns EV charging schedules into grid-aware advisory decisions.
- It combines physics-labeled data, temporal GNN surrogates, OPF repair labels, and runtime safety gates.
- The central contribution is decision support with margins, uncertainty, constraints, and auditability.
- The final system gives EV-side planners a way to adapt schedules without hiding grid limits.

**Visual direction:** Schedule -> predict -> gate -> repair/counter-offer -> audit/dashboard.

### Slide 30 -- Key References

**Layout:** `references`

**Exact on-slide content:**

- pandapower and MATPOWER for AC-PF/OPF semantics.
- Farivar-Low and Gan-Low for radial branch-flow SOCP relaxation.
- Sundstrom-Binding for EV charging with distribution-grid constraints.
- DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM for temporal graph learning.
- Conformal prediction and OOD literature for runtime safety gates.

**Visual direction:** Grouped bibliography cards.

### Slide 31 -- Thank You

**Layout:** `closing`

**Exact on-slide content:**

- Questions?

**Visual direction:** Clean closing slide with subtle grid line motif.

## Backup Slides

### Backup A: What Is a 48-Step Temporal Sequence?

- A scenario is one proposed load/EV/PF case.
- A sequence is one complete all48 trajectory for a root, area, and scenario.
- It contains 48 half-hour timesteps.
- Node/edge/timestep rows collapse into one trainable temporal object.

### Backup B: OPF Label Status Taxonomy

- solved
- solver infeasible
- formulation not applicable
- post-PF infeasible
- relaxation failed validation
- no controllable EV
- no stress / no action needed

### Backup C: Example Advisory Response

- Request: area, station, 48-step schedule, requested energy.
- Response: verdict, reasons, UQ/OOD, counter-offer, audit ID.
- All responses carry model/data/API version metadata.
