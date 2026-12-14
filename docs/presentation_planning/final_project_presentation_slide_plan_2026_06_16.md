# Final Project Presentation Slide Plan

Project: **Smart Grid Optimization with EV Load Integration**  
Prepared: 2026-06-16  
Source decks analyzed:

- `docs/external_inputs/Presentation_Template.pptx`
- `docs/external_inputs/Final Presentation.pptx`
- `docs/external_inputs/Smart Grid Optimization with EV Load Integration.pptx`

## 1. Deck Analysis

### Department Template Structure

The department template expects a classic graduation-project presentation:

1. Problem Definition
2. Aim
3. Objectives
4. Industrial Partner
5. Literature Review
6. Proposed System: Methodology
7. Proposed System: Block Diagram and Flowchart
8. System Specifications
9. System Uniqueness / Originality
10. Testing Procedures
11. Cost Analysis
12. Timetable
13. Limitations and Challenges
14. Conclusion
15. Publications

For this project, the **industrial partner slide should be dropped or replaced** with an **Application Context and Stakeholders** slide. That keeps the department intent -- industry relevance -- without inventing a formal partner.

### Older Project Presentation Lessons

The older deck is useful for narrative, but several parts should be changed:

- It was still too Phase-1/backbone oriented. The final presentation should show the full digital twin and advisory pipeline.
- It used forecasting-heavy language. Forecasting is no longer the core thesis target.
- It described future AI layers as partial/scaffolded. The final deck should present the final architecture and evidence story.
- It did not fully explain the final OPF distinction: heuristic `opf_shift` baseline versus final `opf_ac_ev` radial SOCP with post-AC-PF validation.
- It did not clearly separate grid-side advisory from EV-side RL. The new deck must make that boundary explicit.
- It had useful visuals for system architecture, offline training, and runtime advisory. Keep those concepts but update terminology.

### Final Presentation Style Recommendation

Use the department template order, but make the style match the project:

- Keep section divider slides.
- Use fewer dense paragraph slides.
- Use visual diagrams for architecture, data lake, OPF workflow, runtime API, and dashboard.
- Use measured/projected status labels where metrics are presented.
- Avoid saying "forecasting model" as the central system. Say **schedule evaluation surrogate**.
- Avoid saying "real AC OPF for every all48 scenario". Say **radial branch-flow SOCP relaxation with AC-PF validation**.
- Avoid "EV-side app implemented" unless it is framed as **API-boundary compatibility**.

## 2. Recommended Final Deck Length

Recommended: **30 slides + 3 optional backup slides**.

This is long enough to satisfy the department template and explain the project properly, but still manageable in a 15-25 minute defense if presented quickly.

Suggested timing:

- 15 minutes: use slides 1-24, skip backups and reduce technical details.
- 20 minutes: use slides 1-30.
- 25 minutes: include one or two backup slides if examiners ask.

## 3. Final Slide Plan

### Slide 1 -- Title

**Title:** Smart Grid Optimization for Demand Response with EV Load Integration  

**Purpose:** Open with the final project identity.

**Content:**

- Project title.
- Subtitle: `Grid EV Advisory Digital Twin with Physics-Labeled Temporal Surrogates and OPF-Aware Counter-Offers`.
- Student names and IDs.
- Supervisor.
- Department / university.

**Visual:**

- Use template title style.
- Add a subtle grid/EV/dashboard visual motif, not a generic car photo.

**Avoid:**

- Do not use the old "forecasting action gap" as the title story.

### Slide 2 -- Presentation Roadmap

**Title:** Presentation Roadmap

**Purpose:** Map department-required sections to the project story.

**Content:**

1. Problem and motivation
2. Aim and objectives
3. Literature and design basis
4. Proposed system architecture
5. Data lake and physical labeling
6. Surrogate training and safety gates
7. Runtime advisory API and dashboard
8. Testing, results, cost, timetable
9. Limitations and conclusion

**Visual:**

- Numbered agenda grid.

**Avoid:**

- Do not list "industrial partner". Replace with stakeholder/application context later.

### Slide 3 -- The Real-World Problem

**Title:** EV Charging Schedules Can Be Operationally Valid but Electrically Unsafe

**Purpose:** Define the problem in plain language.

**Content:**

- EV aggregators create charging schedules around users, depots, stations, and energy needs.
- Distribution grids care about voltage, line loading, transformer loading, and feasibility.
- A schedule can be good for users but unsafe for the feeder.
- The project translates EV charging intent into grid-side risk and actionable constraints.

**Visual:**

- Two-column diagram:
  - EV side: users, stations, schedules, energy demand.
  - Grid side: buses, lines, transformers, voltage/loading constraints.
  - Middle: "translation gap".

**Key message:**

`The challenge is not only predicting load; it is evaluating whether a proposed schedule is physically acceptable on the grid.`

### Slide 4 -- Why Traditional Solutions Are Not Enough

**Title:** The Speed-Safety-Trust Trade-Off

**Purpose:** Explain why we need a hybrid system.

**Content:**

- Full AC-PF/OPF is physically meaningful but expensive for interactive scenario exploration.
- Pure ML is fast but unsafe if it returns confident false-safe decisions.
- Operators need reasons, margins, and audit records, not black-box verdicts.
- The system combines physical labels, temporal surrogate models, UQ/OOD gates, OPF repair labels, and dashboard explanations.

**Visual:**

- Triangle: speed, physical validity, explainability.
- Place the project in the center as "hybrid advisory digital twin".

**Avoid:**

- Do not claim the surrogate replaces the solver.

### Slide 5 -- Aim

**Title:** Project Aim

**Purpose:** Match the department template's aim slide.

**Content:**

**Aim:**  
To design, implement, and evaluate a grid-side advisory digital twin that receives proposed EV charging schedules, predicts their 48-step grid impact, classifies safety risk, and returns evidence-backed verdicts or counter-offer constraints.

**Breakdown:**

- Input: 48-step EV/load schedule for an area/station context.
- Output: SAFE / NEAR / VIOLATION / INFEASIBLE-style risk, voltage/loading predictions, UQ/OOD gates, reasons, and counter-offer envelope.
- Scope: advisory and decision support, not automatic utility dispatch.

**Visual:**

- Simple input-output diagram.

### Slide 6 -- Objectives

**Title:** Measurable Project Objectives

**Purpose:** Show how the aim becomes engineering work.

**Content:**

1. Build a V3 all48 data lake from representative LV grid scenarios.
2. Generate AC-PF labels for voltages, line loading, transformer loading, and stress classes.
3. Build a balanced primary-class training dataset for SAFE / NEAR / VIOLATION.
4. Train static and temporal surrogate models for PF response.
5. Implement an OPF-aware label workflow for grid-feasible EV schedule repair.
6. Add UQ, OOD, policy, and physics gates to reduce false-safe risk.
7. Expose a typed runtime advisory API and operator dashboard.
8. Keep audit, model/version metadata, and reproducibility as first-class outputs.

**Visual:**

- 2x4 objective tiles with icons.

**Avoid:**

- Do not state a final false-safe target as already achieved unless the final metric is measured.

### Slide 7 -- Application Context and Stakeholders

**Title:** Application Context: Grid Operator and EV Aggregator

**Purpose:** Replace the industrial-partner slide while preserving industry relevance.

**Content:**

- Grid operator: wants safe voltage/loading operation, traceability, and escalation.
- EV aggregator: wants schedule approval, constraint envelopes, and counter-offers.
- Dashboard operator: needs readable evidence, not raw parquet or model internals.
- EV-side optimizer: can use constraints through an API boundary, not by importing grid internals.

**Visual:**

- Stakeholder map:
  - EV Aggregator -> Advisory API -> Grid Digital Twin -> Operator Dashboard.

**Key wording:**

`The project implements the grid-side advisory oracle. EV-side RL remains a separate system connected through APIs.`

### Slide 8 -- Literature and Research Basis

**Title:** Research Basis Behind the Design

**Purpose:** Cover the literature-review requirement without making it a wall of papers.

**Content:**

Group papers/sources by design decision:

- AC-PF/OPF semantics: pandapower, MATPOWER.
- Radial branch-flow SOCP relaxation: Farivar-Low, Gan-Low.
- EV charging under grid constraints: Sundstrom-Binding and EV scheduling literature.
- Temporal GNN models: DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM.
- UQ/OOD: conformal prediction, OOD detection literature.
- API/dashboard engineering: FastAPI/Pydantic, audit/versioning patterns.

**Visual:**

- "Research -> Implementation Choice" matrix.

**Avoid:**

- Do not list too many full citations on the slide. Put full references near the end.

### Slide 9 -- Proposed System Overview

**Title:** End-to-End Grid EV Advisory Digital Twin

**Purpose:** First full architecture slide.

**Content:**

Show four layers:

1. Offline data generation and labeling.
2. Model training and registry.
3. Runtime advisory API.
4. Dashboard and EV-side API boundary.

**Visual:**

- Architecture block diagram:
  - Scenario Factory -> AC-PF/OPF Labels -> Balanced Dataset -> Surrogate Models -> UQ/OOD/Policy -> API -> Dashboard/EV-side.

**Key message:**

`Solved PF/OPF labels are training targets and evidence, not runtime input features.`

### Slide 10 -- Data Lake and Scenario Factory

**Title:** Data Lake: From Raw Roots to Trainable Scenarios

**Purpose:** Explain the data foundation.

**Content:**

- Primary source: V3 empirical balanced all48 plus older V3 where needed for primary-class balance.
- Required files: scenario manifest, injection timeseries, PF node labels, PF edge labels, electrical nodes, electrical edges.
- A sequence means one complete 48-step trajectory for one `(root, area, scenario)` key.
- Each sequence contains 48 half-hour timesteps.
- Static rows and temporal sequences are different counting units.

**Important numbers:**

- Static rows accepted: `55,755`.
- Temporal sequences accepted: `62,826`.
- Classification pool rows: `113,540`.
- Target per primary temporal class: `20,942`.

**Visual:**

- Data pipeline diagram from roots -> scenarios -> sequences -> model cache.

### Slide 11 -- Data Balancing Strategy

**Title:** Balancing the Dataset Around Grid Risk

**Purpose:** Explain why the project did not simply use random scenarios.

**Content:**

- Random sampling produced too many easy/safe cases.
- We targeted boundary, near, violation, public-EV, fleet, and diagnostic cases.
- Final accepted dataset is primary-class balanced:
  - SAFE: 33.3%
  - NEAR: 33.3%
  - VIOLATION: 33.3%
- INFEASIBLE is status evidence, not regression target.
- Subclasses are retained as diagnostic metadata, not guaranteed balanced classes.

**Visual:**

- Before/after class distribution bar chart:
  - Raw: SAFE 17.4%, NEAR 24.6%, VIOLATION 51.1%, INFEASIBLE 6.9%.
  - Balanced temporal: 33.3/33.3/33.3.

**Avoid:**

- Do not say subclass-perfect balance.

### Slide 12 -- Physical Labeling: AC Power Flow

**Title:** AC-PF Labels: The Physical Ground Truth

**Purpose:** Explain the PF labeling stage.

**Content:**

- For each scenario, AC power flow generates:
  - node voltage `vm_pu`;
  - edge loading percent;
  - graph-level minimum voltage;
  - max line/transformer loading;
  - stress score;
  - risk class.
- AC-PF labels supervise the PF surrogate.
- Solved PF labels are never leaked as input features.

**Visual:**

- Feeder diagram with voltage and loading labels.

### Slide 13 -- Final OPF Label Workflow

**Title:** OPF-Aware Repair Labels: Radial SOCP + AC-PF Validation

**Purpose:** Explain the final OPF concept accurately.

**Content:**

- Older `opf_shift` is a heuristic baseline.
- Final `opf_ac_ev` workflow has two engines:
  - single-step pandapower AC OPF for evidence/debugging;
  - all48 radial branch-flow SOCP relaxation for scalable EV schedule repair labels.
- Accepted labels require:
  - topology eligibility;
  - solver success;
  - SOCP tightness;
  - energy accounting;
  - post-control AC-PF validation.
- Failures are preserved as auditable statuses.

**Visual:**

- OPF loop:
  - proposed schedule -> SOCP repair -> tightness check -> post-AC-PF -> valid label or explicit rejection.

**Precise claim:**

`This is not a claim of guaranteed global nonlinear AC OPF for every scenario; it is a validated radial relaxation workflow.`

### Slide 14 -- System Methodology

**Title:** Methodology: Build Truth, Train Surrogate, Gate Decisions

**Purpose:** Satisfy methodology slide in department template.

**Content:**

Three-stage methodology:

1. **Truth generation:** scenario factory + AC-PF/OPF labels.
2. **Surrogate learning:** temporal GNN predicts 48-step physical response.
3. **Runtime advisory:** UQ/OOD/policy gates decide OK, cautious, reject, or counter-offer.

**Visual:**

- Three-lane workflow.

**Avoid:**

- Do not present forecasting as the main method.

### Slide 15 -- Temporal Surrogate Model

**Title:** Temporal PF Surrogate: 48-Step Schedule to 48-Step Grid Response

**Purpose:** Explain Notebook 36 in one slide.

**Content:**

- Input: known proposed 48-step injections/schedules.
- Output: predicted 48-step PF response:
  - voltage;
  - line loading;
  - transformer loading;
  - stress/risk class.
- Area-held-out split prevents leakage across grid areas.
- Models benchmarked:
  - persistence, time-index mean, ridge, hist-gradient boosting;
  - GConvGRU/T-GCN;
  - EdgeTemporalPFNet.

**Visual:**

- Sequence-to-sequence diagram:
  - 48 input bars -> temporal graph model -> 48 output risk/margin bars.

### Slide 16 -- Model Comparison and Safety Metrics

**Title:** Model Results: Accuracy Is Not Enough

**Purpose:** Show evidence while focusing on safety.

**Content:**

Key measured temporal results:

- `edge_temporal_pfnet`
  - voltage MAE: `0.0099`
  - line MAE: `6.2354`
  - macro F1: `0.4979`
  - violation recall: `0.6981`
  - false-safe: `0.3012`
- `gconv_gru_tgcn`
  - voltage MAE: `0.0109`
  - line MAE: `5.2507`
  - macro F1: `0.4917`
  - violation recall: `0.6598`
  - false-safe: `0.3206`
- Persistence/time-index baselines have false-safe rate `1.0`, so they are unsafe for approval.

**Interpretation:**

- Temporal GNNs are research-useful and much better than naive baselines.
- Raw model output is not enough for autonomous approval.
- UQ/OOD/policy gates remain mandatory.

**Visual:**

- Small ranking table or bar chart: false-safe lower is better, violation recall higher is better.

### Slide 17 -- UQ, OOD, and Policy Gates

**Title:** Safety Gates Prevent Confident Unsafe Approvals

**Purpose:** Explain the safety layer.

**Content:**

- UQ: prediction intervals for voltage/loading.
- OOD: detects high EV penetration, unusual topology, or unfamiliar schedule shape.
- Physics gate: checks whether predicted/evidence values approach hard constraints.
- Policy engine: maps evidence into OK / CAUTIOUS / REJECT.
- Counter-offer engine: returns actionable schedule constraints.

**Visual:**

- Decision flow:
  - model prediction -> UQ -> OOD -> physics gate -> policy -> verdict.

**Key sentence:**

`High accuracy does not remove the false-safe problem; the final decision uses gates and audit logic.`

### Slide 18 -- Runtime Advisory API

**Title:** Runtime API: The Contract Between EV Side and Grid Side

**Purpose:** Explain how the system is used.

**Content:**

- EV-side submits:
  - area/station context;
  - 48-step proposed schedule;
  - requested energy and metadata.
- Grid-side returns:
  - verdict;
  - predicted risk;
  - UQ/OOD flags;
  - binding constraints;
  - counter-offer;
  - audit ID;
  - model/data/version metadata.

**Visual:**

- Request/response schema card.

**Important boundary:**

`The API gives grid constraints to the EV-side optimizer; it does not directly control user charging behavior.`

### Slide 19 -- Counter-Offer Workflow

**Title:** From Rejection to Actionable Counter-Offer

**Purpose:** Show why the system is useful beyond classification.

**Content:**

- Bad output: "Reject this schedule."
- Useful output:
  - when/where the constraint binds;
  - voltage/thermal reason;
  - allowed power envelope;
  - repaired or partially repaired schedule proposal;
  - escalation if uncertainty or OPF validation fails.

**Visual:**

- Before/after schedule chart:
  - original EV load;
  - repaired/counter-offer envelope;
  - constraint band.

### Slide 20 -- Operator Dashboard

**Title:** Dashboard: Evidence for Operators, Not Raw Model Output

**Purpose:** Show the UI/operational surface.

**Content:**

- Roles:
  - Grid Operator;
  - EV Operator;
  - Admin.
- Dashboard shows:
  - topology;
  - station/PCC trace;
  - scenario replay;
  - advisory verdicts;
  - source-status chips;
  - audit IDs;
  - OPF availability/status.
- Missing data is labeled as unavailable/partial, not silently shown as zero.

**Visual:**

- Use screenshot from final twin dashboard if available.

**Caveat:**

`Station views are advisory/source-trace views unless a normalized real station-session ledger is included.`

### Slide 21 -- System Specifications

**Title:** System Specifications and Data Contracts

**Purpose:** Match department system-specification requirement.

**Content:**

- Horizon: 48 half-hour timesteps.
- Input features:
  - static node/edge electrical features;
  - base P/Q, EV P/Q, total P/Q.
- Targets:
  - node voltage;
  - edge loading;
  - graph stress;
  - class/risk;
  - OPF repair labels.
- Split: area-held-out.
- Versioning:
  - data version;
  - model version;
  - OPF contract;
  - API schema;
  - run timestamp.

**Visual:**

- Contract table with input/target/version columns.

### Slide 22 -- Testing Procedures

**Title:** Testing and Validation Strategy

**Purpose:** Satisfy department testing slide.

**Content:**

Testing layers:

1. Data tests:
   - required files;
   - complete 48-step sequences;
   - schema width consistency;
   - leakage prevention.
2. Model tests:
   - baseline comparison;
   - area-held-out metrics;
   - false-safe and violation recall.
3. OPF tests:
   - contract validation;
   - topology eligibility;
   - SOCP tightness;
   - post-AC-PF validation.
4. Runtime/API tests:
   - schema validation;
   - UQ/OOD behavior;
   - counter-offer/audit outputs.
5. Dashboard tests:
   - build;
   - role views;
   - source-status labels.

**Visual:**

- Test pyramid adapted to this project.

### Slide 23 -- Key Evaluation Evidence

**Title:** Evaluation Snapshot

**Purpose:** Put the most important numbers in one place.

**Content:**

Use four tiles:

1. Data lake:
   - 62,826 accepted temporal sequences.
   - 55,755 accepted static rows.
2. Class balance:
   - SAFE/NEAR/VIOLATION at 33.3% temporal balance.
3. Temporal model:
   - EdgeTemporalPFNet best measured false-safe among temporal GNNs: `0.3012`.
   - GConvGRU best measured line MAE: `5.2507`.
4. OPF canary:
   - filtered readiness canary reached `80%` valid regression labels in 20-row evidence batch.

**Visual:**

- Four large-number cards.

**Caveat:**

Include small status text: measured / canary / acceptance target where appropriate.

### Slide 24 -- Contributions and Originality

**Title:** Main Contributions

**Purpose:** Match uniqueness/originality slide.

**Content:**

1. Grid-side EV advisory architecture connecting schedules to feeder physics.
2. V3 all48 physics-labeled dataset with primary-class balancing.
3. Temporal PF surrogate benchmark for 48-to-48 schedule evaluation.
4. Safety-aware evaluation using false-safe rate, violation recall, UQ/OOD gates.
5. OPF AC-EV repair label contract using radial SOCP and post-AC-PF validation.
6. Runtime advisory API with audit/version metadata.
7. Operator dashboard with role-aware evidence and source-status semantics.

**Visual:**

- Contribution wheel or 2x3 cards.

### Slide 25 -- Cost and Resource Analysis

**Title:** Cost and Resource Analysis

**Purpose:** Satisfy department cost-analysis requirement.

**Content:**

Mention project resource categories:

- Local workstation compute:
  - scenario analysis;
  - notebook cache building;
  - model training.
- Distributed CPU sessions:
  - scenario generation and OPF labeling.
- Storage:
  - V3 datasets;
  - temporal cache;
  - checkpoints;
  - dashboard artifacts.
- Software:
  - Python, pandapower, PyTorch, PyG Temporal, CVXPY, FastAPI, React.

**Suggested comparison:**

- Research prototype using open-source stack versus commercial grid simulation/digital twin tooling.
- Open-source approach reduces licensing cost but increases engineering/data-management effort.

**Visual:**

- Cost categories table, not exact procurement unless you have final numbers.

### Slide 26 -- Timetable and Work Plan

**Title:** Timetable and Work Plan

**Purpose:** Match department timetable requirement.

**Content:**

Suggested phases:

1. Problem definition and architecture.
2. Scenario factory and AC-PF labeling.
3. Data lake, cleaning, balancing, and manifests.
4. Static surrogate and temporal surrogate notebooks.
5. OPF AC-EV repair label workflow.
6. Runtime advisory API.
7. Dashboard and role-based evidence UI.
8. Final evaluation, thesis, and presentation.

**Visual:**

- Horizontal timeline or compact Gantt chart.

**Avoid:**

- Do not include too many dates if they are messy. Use phase blocks.

### Slide 27 -- Limitations and Challenges

**Title:** Limitations and How We Addressed Them

**Purpose:** Satisfy department limitations slide honestly.

**Content:**

Limitations:

- Subclass balance is not perfect.
- Temporal models still require safety gates due false-safe risk.
- OPF radial SOCP is a relaxation, not guaranteed global nonlinear AC OPF.
- Some topologies are formulation-not-applicable.
- EV-side RL is separate and API-integrated, not owned by the grid-side project.
- Full real station/session telemetry needs a normalized ledger.

Responses:

- Use primary-class balancing.
- Use UQ/OOD/policy gates.
- Use post-AC-PF validation for OPF labels.
- Preserve failures as auditable statuses.
- Keep typed API contracts.
- Label source status in dashboard.

**Visual:**

- Challenge -> mitigation table.

### Slide 28 -- Final System Boundary

**Title:** What the System Does and Does Not Claim

**Purpose:** Prevent examiner misunderstanding.

**Content:**

**Does:**

- Evaluates EV schedules against grid constraints.
- Predicts voltage/loading risk.
- Provides conservative verdicts and counter-offers.
- Records audit/version metadata.
- Supports EV-side optimizer through APIs.

**Does not:**

- Directly dispatch chargers.
- Replace the grid operator.
- Claim globally exact nonlinear AC OPF for every schedule.
- Use solved labels as runtime inputs.
- Claim perfect subclass balance.

**Visual:**

- Two-column "Does / Does Not" table.

### Slide 29 -- Conclusion

**Title:** Conclusion

**Purpose:** End with the value proposition.

**Content:**

- The project turns EV charging schedules into grid-aware advisory decisions.
- It uses physics-labeled data, temporal GNN surrogates, OPF repair labels, and runtime safety gates.
- The central contribution is not just prediction; it is decision support with margins, uncertainty, constraints, and auditability.
- The final system gives EV-side planners a way to adapt schedules without hiding grid limits.

**Visual:**

- One clean summary diagram:
  - Schedule -> Predict -> Gate -> Repair/Counter-offer -> Audit/Dashboard.

### Slide 30 -- References

**Title:** Key References

**Purpose:** Academic closure.

**Content:**

Group references:

- pandapower and MATPOWER for AC-PF/OPF.
- Farivar-Low and Gan-Low for radial branch-flow SOCP.
- Sundstrom-Binding for EV grid-constrained charging.
- DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM for temporal graph learning.
- Conformal prediction and OOD detection literature.

**Visual:**

- Small grouped bibliography, not full dense list.

### Slide 31 -- Thank You

**Title:** Thank You

**Purpose:** End slide.

**Content:**

- "Questions?"
- Optional: repo/demo/dashboard link if allowed.

**Visual:**

- Clean closing slide.

## 4. Optional Backup Slides

### Backup A -- Definition of a Temporal Sequence

**Title:** What Is a 48-Step Temporal Sequence?

**Content:**

- A scenario is one proposed load/EV/PF case.
- A temporal sequence is one complete all48 trajectory for a `(root, area, scenario)` key.
- It contains 48 half-hour timesteps.
- Node/edge/timestep rows collapse into one trainable temporal object.

### Backup B -- OPF Status Taxonomy

**Title:** OPF Label Status Taxonomy

**Content:**

- solved
- solver infeasible
- formulation not applicable
- post-PF infeasible
- relaxation failed validation
- no controllable EV
- no stress / no action needed

Use this if asked why not every OPF row becomes a regression label.

### Backup C -- API Example

**Title:** Example Advisory Response

**Content:**

Show one compact request/response:

- request: area, station, 48-step schedule;
- response: verdict, reasons, UQ/OOD, counter-offer, audit ID.

## 5. What To Reuse From Old Decks

Reuse:

- Problem framing around EV charging/grid translation.
- The "speed versus safety" trade-off.
- System architecture visual concept.
- Offline training workflow visual concept.
- Runtime advisory service visual concept.
- Operator dashboard story.

Replace:

- Forecasting-heavy methodology.
- "Phase 1 only" status framing.
- Weak/old OPF proxy language.
- Any implication that the project directly controls charger dispatch.
- Any implication that subclass balance is perfect.

## 6. Recommended Slide Order Against Department Template

| Department Topic | New Slide(s) |
|---|---|
| Problem Definition | 3, 4 |
| Aim | 5 |
| Objectives | 6 |
| Industrial Partner | replaced by 7: Application Context and Stakeholders |
| Literature Review | 8 |
| Methodology | 9, 10, 11, 12, 13, 14 |
| Block Diagram / Flowchart | 9, 13, 17, 18 |
| System Specifications | 21 |
| Uniqueness / Contributions | 24 |
| Testing Procedures | 22 |
| Cost Analysis | 25 |
| Timetable | 26 |
| Limitations and Challenges | 27, 28 |
| Conclusion | 29 |
| Publications / References | 30 |

## 7. Recommended Narrative In One Sentence

This project builds a grid-side EV advisory digital twin that learns from physics-labeled 48-step scenarios, predicts grid stress from proposed EV schedules, gates unsafe or uncertain outputs, and returns auditable counter-offer constraints to EV-side schedulers and grid operators.
