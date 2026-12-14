# Final Presentation.pptx

Slides: 32 | Size: 21,703,054 bytes | Dimensions: {'cx': 18288000, 'cy': 10287000, 'aspect': 1.778}

## Slide 1: Smart Grid Optimization

Layout: BLANK | images=5 | pictures=1 | charts=0 | tables=0 | shapes=15

- Smart Grid Optimization
- F
- or Demand Response 
- W
- ith EV Load
- Integration
- Presented By: Raya El Said  
-  .  
-  - 220203
-                            Youssef Azzam - 222843
- Supervised By: Dr. Samer Ibrahim

## Slide 2: Page - 

Layout: BLANK | images=1 | pictures=10 | charts=0 | tables=0 | shapes=26

- Page - 
- 02
- TODAY
- ’S AGENDA
- 01
- Introduction
- 02
- Problem Definition
- 03
- Aim & Objectives
- 04
- Literature Review
- 0
- 5
- Methodology
- 0
- 6
- System Architecture
- 0
- 9
- Timetable & Status
- 10
- Conclusion & Future Work
- 0
- 8
- Contributions
- 0
- 7
- Implementation

## Slide 3: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 03
- 01
- Introduction

## Slide 4: THE RISE OF 

Layout: BLANK | images=1 | pictures=0 | charts=0 | tables=0 | shapes=35

- THE RISE OF 
- ELECTRIC VEHICLES
- 14M+ Global EV Sales (2024)
- A massive jump from ~0.3M in 2014. The transition to electric mobility is exponential and inevitable (IEA, 2024)
- .
- >90% Peak Transformer Loading
- ±5% Strict Voltage Limits
- Distribution grids already operate near capacity during evening peaks, before adding EV loads.
- Unmanaged "Plug-and-Charge" behavior causes immediate voltage sags, violating ANSI safety standards and risking outages (Tayri & Ma, 2025).
- Page - 
- 04

## Slide 5: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 05
- 02
- Problem Definition

## Slide 6: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=20

- Page - 
- 06
- THE 
- FORECASTING-ACTION
-  GAP
- Advanced Forecasts
- Accurate predictions exist but are siloed.
- →
- Proposals Arrive
- Schedules lack real-time feasibility feedback.
- →
- Reactive Operations
- Post-facto violations occur, leading to grid stress.
- We need proactive, scenario-aware recommendations.

## Slide 7: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=18

- Page - 
- 07
- THE 
- SAFETY
- -INTELLIGENCE
-  TRADE-OFF
- Traditional 
- AC-OPF
- Guarantees Safety
- But requires minutes to solve, making it impractical for interactive advisory.
- VS
- Pure 
- AI Models
- Fast & Adaptive
- But behave as black-boxes, risking physical violations and operator distrust.
- Our Solution: A hybrid surrogate approach combining GNN speed with physics validation.

## Slide 8: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=18

- Page - 
- 08
- THE TRUST 
- DEFICIT
- Operators reject opaque "REJECT" flags. They demand evidence and actionable insights.
- Our Solution: Explainable AI
- Provide constraint-level evidence and 
- counterfactual explanations 
- to guide schedule adjustments.
- ❌ Opaque Rejection
- "REJECT this schedule."
- ✅ Explainable Verdict
- "Rejected: Thermal headroom 7% < 10% limit at T-12."
- "Reduce power by 15kW 15:00-16:00 to approve."

## Slide 9: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 09
- 03
- Aim & Objectives

## Slide 10: PROJECT 

Layout: BLANK | images=1 | pictures=0 | charts=0 | tables=0 | shapes=28

- PROJECT 
- AIM
- Real Time
- Human Oversight
- Safety First
- Sub-second topology-aware inference
- Actionable explanations, not black-box verdicts.
- Physics-backed "False-Safe" limits.
- Page - 
- 10
- To design, prototype, and evaluate a real-time advisory system for EV charging feasibility on a distribution feeder.

## Slide 11: KEY 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=36

- KEY 
- OBJECTIVES
- 01
- 04
- 02
- 05
- 03
- < 1% False-Safe Rate
- > 93% Statistical Coverage
- Sub-2s Latency (P95)
- < 15% Escalation Rate
- 1000x Speedup vs AC-OPF
- Page - 
- 11

## Slide 12: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 12
- 04
- Literature Review

## Slide 13: Page - 

Layout: BLANK | images=1 | pictures=3 | charts=0 | tables=0 | shapes=41

- Page - 
- 13
- LITERATURE 
- REVIEW
- THE FOUNDATION 
- (TOPOLOGY AWARENESS)
- THE 
- SAFETY
-  NET
- (
- UNCERTAINTY
-  QUANTIFICATION)
- THE HUMAN INTERFACE
- (EXPLAINABILITY)
- Paper:
- Liu et al. (2022) -
- “Topology-aware graph neural networks for learning feasible AC-OPF solutions”
- Methodology:
- Used Graph Neural Networks (GNNs) to approximate complex grid physics for real-time speed.
- Key Point:
- GNNs handle varying grid structures better than standard deep learning.
- The Gap:
- Deterministic only. 
- Lacks uncertainty quantification for safety.
- Paper:
- O'Connor et al. (2025) -
- “Uncertainty quantification of electricity price forecasts in the day-ahead and balancing markets using conformal prediction”
- Methodology:
- Applied Conformal Prediction (CP) for rigorous confidence intervals.
- Key Point:
- Provides statistical guarantees independent of data distribution.
- The Gap:
- Temporal focus.
- Applied to time-series (prices), not spatial grid constraints.
- Paper: 
- Arabzadeh & Frank (2025) -
- “A Four-Dimensional Analysis of Explainable AI in Energy Forecasting: A Domain-Specific Systematic Review
- “
- Methodology:
- Defined taxonomy of operator requirements for XAI.
- Key Point: 
- "Black box" models are unacceptable for critical infrastructure.
- The Gap: 
- Theoretical framework.
- Lacks actionable implementation for operator advice.

## Slide 14: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 14
- Methodology
- 05

## Slide 15: Page - 

Layout: BLANK | images=1 | pictures=1 | charts=0 | tables=0 | shapes=33

- Page - 
- 15
- CORE 
- METHODOLOGY
- Stress Score
- Time-Series Forecasting
- Trust Foundation
- GNN Surrogate
- A single metric to quantify grid stress. Condenses Multiple Dimensions:
- Voltage & Thermal Margins
- Transformer Headroom
- OOD Score & Model Disagreement
- Short-horizon net-load + PV predictor.
- • Captures temporal patterns
- Explainable, confident, and aware AI through UQ + OOD.
- • Conformal prediction
- • Mahalanobis distance
- • 95% coverage guarantee
- Ultra-fast grid safety validator using Graph Neural Networks.
- • 1000x faster than AC-OPF
- • Physics-grounded training

## Slide 16: 06

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- 06
- Page - 
- 16
- System Architecture

## Slide 17: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=27

- Page - 
- 17
- SENSE-PREDICT-ADVISE
-  PIPELINE
- SENSE
- Ingest telemetry, forecasts, and EV proposals.
- →
- PREDICT
- GNN ensemble outputs voltages & loadings with PIs.
- →
- ADVISE
- The policy
-  engine issues verdicts and explanations.
- Operator Dashboard displays ranked recommendations: 
- OK
-  / 
- Cautious
-  / Reject.
- →
- OPTIMIZE
- Surrogate AC-OPF runs in to estimate the optimal solution. 

## Slide 18: Page - 

Layout: BLANK | images=1 | pictures=1 | charts=0 | tables=0 | shapes=18

- Page - 
- 18
- SYSTEM BLOCK
-  DIAGRAM
- Model versioning → deployable surrogate bundle 
- Offline scenario factory → labeled 
- dataset 
- Schedule input + security → authenticated advisory request (who/what/when logged)
- Advisory service → verdict + explanations 
- Audit system → traceability 
- Figure 1: Visual adaptation of Thesis Figure 3.4: Proposed System Architecture

## Slide 19: Page - 

Layout: BLANK | images=3 | pictures=3 | charts=0 | tables=0 | shapes=7

- Page - 
- 19
- OFFLINE TRAINING
-  PIPELINE
- Figure 2: Offline Training Workflow

## Slide 20: RUNTIME ADVISORY

Layout: BLANK | images=1 | pictures=1 | charts=0 | tables=0 | shapes=18

- RUNTIME ADVISORY
-  SERVICE
- Figure 3: A Lower Level Design For Runtime Advisory Service
- Runtime forecast client adds short-horizon 
- load & PV
- EV aggregator submits schedule → 
- Advisory API
- GNN ensemble +  conformal+ 
- UQ & OOD module
-  → 
- PIs for V & loading + 
- confidence 
- Policy + stress score 
- S(t)
-  → OK / Cautious / Reject
- Final verdict & reasons → 
- Operator dashboard + logs
- Page - 20

## Slide 21: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 21
- 0
- 7
- Implementation

## Slide 22: Page - 

Layout: BLANK | images=3 | pictures=3 | charts=0 | tables=0 | shapes=32

- Page - 
- 22
- PHASE 1 - Results
- Scenarios 
- G
- enerated
- N = 
- 1000
- Convergence
- PF solved steps / total steps
- 97.8
- %
- Stress 
- C
- overage
- 150 /
- 350 
- / 
- 500
- Safe / Near / Violation counts
- Worst 
- V
- oltage
- v_min = 0.5965 p.u.
- Minimum across buses 
- and time
- Worst thermal
- trafo_max = 
- 215.3
- %
- Line_max = 189.8%
- Figure 4: Thermal loading For Scenario 40
- Figure 5: Voltage Graph for 
- Scenario
-  40
- Figure 6: Stress Score 
- Graph for Scenario 40

## Slide 23: PHASE 1 — OUTPUT BLUEPRINT

Layout: BLANK | images=2 | pictures=2 | charts=0 | tables=0 | shapes=6

- PHASE 1 — OUTPUT BLUEPRINT
- Page - 
- 23

## Slide 24: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 24
- Contributions
- 08

## Slide 25: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=38

- Page - 
- 25
- NOVEL 
- CONTRIBUTIONS
- Safety-First Decision Policy
- Conservative policy uses 
- PI
-  + 
- OOD
-  flags → OK / CAUTIOUS / REJECT, with audit logs and “what/where/when” diagnostics.
- End-to-End Hybrid Advisory Workflow
- Fast 
- GNN
-  screening + calibrated 
- UQ/PI
-  + selective 
- AC PF/OPF
-  escalation to keep decisions fast 
- and
-  physics-safe.
- Physics-Grounded Scenario Factory
- Realistic time-series EV injections and grid profiles → labeled dataset using 
- AC PF
-  (and optional 
- OPF
- ) with traceable margins.
- Unified Stress Score S(t) + Tiers
- A single risk signal built from voltage + thermal + convergence, plus interpretable tiers (safe/near/violation) for operators.

## Slide 26: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 26
- Timetable & Status
- 09

## Slide 27: Page - 

Layout: BLANK | images=1 | pictures=1 | charts=0 | tables=0 | shapes=6

- Page - 
- 27
- WEEK PROJECT 
- TIMELINE

## Slide 28: Page - 

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=7

- Page - 
- 28
- Conclusion
- 10

## Slide 29: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=12

- Page - 
- 29
- Phase 1 delivered a physics-grounded offline lab: realistic EV time-series + grid simulation → labeled dataset with stress & margins.
- Next phases add fast screening (
- GNN
- ) with calibrated 
- UQ/PI
-  and 
- OOD
-  detection to prevent false-safe approvals near limits.
- Final system targets operator usability: OK/CAUTIOUS/REJECT + “what/where/when” constraint explanations, with selective 
- AC PF/OPF
-  escalation.
- CONCLUSION

## Slide 30: 

Layout: BLANK | images=1 | pictures=1 | charts=0 | tables=0 | shapes=0

- (no text)

## Slide 31: Page - 

Layout: BLANK | images=0 | pictures=0 | charts=0 | tables=0 | shapes=19

- Page - 
- 31
- Key References
- A. Tayri and X. Ma 
- - “Grid Impacts of Electric Vehicle Charging: A Review of Challenges and Mitigation Strategies,” 
- Energies
- , vol. 18, no. 14, p. 3807, 2025.
- J. O’Connor et al.
- , “Uncertainty quantification of electricity price forecasts in the day-ahead and balancing markets using conformal prediction,” 
- Energy and AI
- , p. 100571, 2025.
- S. Liu, C. Wu, and H. Zhu, 
- “Topology-aware graph neural networks for learning feasible and adaptive AC-OPF solutions,” 
- IEEE Transactions on Power Systems
- , vol. 38, no. 6, pp. 5660–5670, 2022.
- V. Arabzadeh and R. Frank,
-  “A Four-Dimensional Analysis of Explainable AI in Energy Forecasting: A Domain-Specific Systematic Review,” 
- Machine Learning and Knowledge Extraction
- , vol. 7, no. 4, p. 153, 2025.
- International Energy Agency (IEA),
-  “Global EV Outlook 2024: Moving towards mainstream,” Paris, 2024.
- Additional references available in the full thesis bibliography.

## Slide 32: THANK YOU

Layout: BLANK | images=6 | pictures=8 | charts=0 | tables=0 | shapes=9

- THANK YOU

# Smart Grid Optimization with EV Load Integration.pptx

Slides: 37 | Size: 11,906,552 bytes | Dimensions: {'cx': 12192000, 'cy': 6858000, 'aspect': 1.778}

## Slide 1: Smart Grid Optimization

Layout: DEFAULT | images=4 | pictures=4 | charts=0 | tables=0 | shapes=9

- Smart Grid Optimization
- with EV Load Integration
- Implementation Progress: Backbone, Context Integration, and Next Steps
- Presented By
- Raya El Said        -    220203
- Youssef Azzam   -    222843
- Supervised By
- Dr. Samer Ibrahim

## Slide 2: Today's Agenda

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=43

- Today's Agenda
- 01
- Project Foundation
- Project Overview, Problem Definition, Aim & Objectives
- 0
- 2
- Full System Vision
- End-to-End Goal, Advisory Role, System Scope
- 0
- 3
- Data Sources and Context
- SimBench, Depot Behavior Data, Grid Context Inputs
- 0
- 4
- Phase Status and Current Position
- What Is Implemented, In Progress, Scaffolded, and Planned
- 0
- 5
- Implemented Phase 1 Backbone
- Offline Lab, SimBench Pipeline, Current Demo
- 0
- 6
- Realism Gap and Hybrid Direction
- Limitation Discovery, Data Strategy Pivot, Contextualized Approach
- 0
- 7
- Current Outputs and API Boundary
- Dashboard Outputs, Backend Flow, Grid-Side Contract
- 0
- 8
- Evaluation Progress and Comparative Plan
- Current Metrics, Test Scenarios, Comparative Analysis Plan
- 0
- 9
- Time Plan, Ownership, and Next Steps
- Gantt Chart, Task Ownership, Upcoming Work
- 1
- 0
- Conclusion
- Key Takeaways, Current Standing, Final Direction
- ‹#›

## Slide 3: 01

Layout: DEFAULT | images=1 | pictures=1 | charts=0 | tables=0 | shapes=4

- 01
- Project
- Foundation
- ‹#›

## Slide 4: PROJECT FOUNDATION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=25

- PROJECT FOUNDATION
- Project Overview
- Our Role
- Build the 
- grid-evaluation engine
- Input
- Charging intent from the 
- EV side
- Output
- Feasibility, stress,
-  and 
- safe decision support
- Current 
- Position
- Offline backbone 
- implemented and producing 
- electrical truth
- Our role is to build the grid-evaluation engine that takes EV charging intent from the EV-side system and evaluates it against feeder physics. The project is about translating charging behavior into electrical consequences.
- ‹#›

## Slide 5: PROJECT FOUNDATION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=30

- PROJECT FOUNDATION
- Problem Definition
- The Charging–Grid Translation Problem
- Charging Systems
- Users & schedules
- Stations & locations
- Urgency & priority
- Grid Systems
- Buses & lines
- Transformers
- Voltage & loading
- The Core Challenge
- A schedule may look 
- operationally good
-  and still be 
- electrically unsafe
- . The real challenge is to 
- translate 
- charging intent
-  into 
- feeder impact
- ,
- and then 
- translate 
- feeder impact into a
- safe
-  and
- explainable grid-side decision
- .
- ‹#›

## Slide 6: PROJECT FOUNDATION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=30

- PROJECT FOUNDATION
- Aim & Objectives
- PROJECT AIM
- To build a 
- grid-side decision-support pipeline
-  for EV load integration on a distribution feeder.
- Key Objectives
- 01
- Build a working feeder-evaluation backbone
- 02
- Inject EV demand into the grid model
- 03
- Run AC power flow and extract safety margins
- 04
- Strengthen realism using real network context and real depot behavior data
- Note:
-  Later AI layers (forecasting, surrogate modeling, UQ/OOD, OPF repair)
-  remain part of the full system design; this presentation focuses on the implemented backbone and the current integration progress.
- 05
- Prepare the foundation for later AI layers
- 0
- 6
- Establish a comparative evaluation plan
- ‹#›

## Slide 7: 02

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 02
- Full System 
- Vision
- ‹#›

## Slide 8: FULL SYSTEM VISION

Layout: DEFAULT | images=1 | pictures=1 | charts=0 | tables=0 | shapes=15

- FULL SYSTEM VISION
- End-to-End Advisory Vision
- Figure 1: 
- End-to-end advisory workflow, adapted and simplified from Figure 3.1 in the thesis.
- ‹#›

## Slide 9: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 3
- Data Sources 
- and Context
- ‹#›

## Slide 10: DATA SOURCES AND CONTEXT

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=45

- DATA SOURCES AND CONTEXT
- Data Sources and Context Overview
- Sources
- SimBench + Optimise Prime + UKPN
- Merge / Context
- Align, map, and contextualize
- Execution
- Feeder build + EV injection + AC PF
- Decision
- Verdicts, stress, outputs, API
- SimBench
- The 
- electrical skeleton
-  — solver-ready backbone for execution
- Optimise Prime
- The 
- behavior layer
-  — real EV/depot operational data
- UKPN
- The 
- context layer
-  — same-country grid context
- Key Insight:
-  SimBench is the current solver-ready execution backbone, while Optimise Prime and UKPN strengthen realism and context without replacing the physics engine.
- ‹#›

## Slide 11: DATA SOURCES AND CONTEXT

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=40

- DATA SOURCES AND CONTEXT
- Optimise Prime = The Behavior Layer
- Optimise Prime is 
- more than an EV dataset
- . In WS2, it gives us the
- operational depot layer
- missing from a benchmark-only feeder study.
- WS2 Gives Us
- Depots
- Site structure
- EVs
- Vehicle fleet
- Chargers
- Infrastructure
- Building Load
- Base demand
- Telemetry
- Real measurements
- Constraints
- Operational limits
- What It Adds:
-  Real depot behavior 
- — who is charging, where the depot is, how the chargers behave, how the building load behaves, and what operational constraints were active.
- ‹#›

## Slide 12: DATA SOURCES AND CONTEXT

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=32

- DATA SOURCES AND CONTEXT
- UKPN = The Context Layer
- UKPN contributes the 
- real same-jurisdiction grid context layer
- . It improves
- locality, calibration, and utility relevance 
- .
- UKPN Gives Us
- Same-Country Context
- UK grid standards, regulations, and operational practices
- Site & Transformer
- Local grid infrastructure context and capacity constraints
- Planning Context
- Utility planning data and operational demand patterns
- Utility Grounding
- Distribution network operator (DNO) relevant context
- What It Does Not Do Alone
- UKPN does 
- not
-  replace SimBench as the 
- current execution backbone 
- . It localizes, constrains, and calibrates it.
- ‹#›

## Slide 13: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 4
- Phase Status 
- and Current Position
- ‹#›

## Slide 14: SYSTEM ARCHITECTURE

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=34

- SYSTEM ARCHITECTURE
- Implementation Status Overview
- Key Insight
- The architecture 
- stayed the same
- . The 
- implementation emphasis
-  changed.
- Why the Shift?
- Phase 1
-  became the 
- truth-generating foundation
-  for everything else. Every later layer depends on the quality of the truth pipeline created in Phase 1.
- Current Reality
- More effort moved into 
- Phase 1
-  to 
- reduce risk
-  for all later phases. This is engineering risk reduction, not delay.
- Implementation Timeline
- Completed
- Phase 1 Core
- Completed
- Context Integration
- Current Focus
- Stabilization
- Upcoming
- AI Layers
- ‹#›

## Slide 15: SYSTEM ARCHITECTURE

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=56

- SYSTEM ARCHITECTURE
- Phase-By-Phase Status
- P1
- Offline Lab
- Feeder build, EV injection, AC PF, stress scoring, exports
- Implemented
- P2
- Context Integration
- UKPN + Optimise Prime alignment, merge logic, contextualized feeder grounding
- Implemented
- P3
- Surrogate
- Faster approximations from physics truth
- Partial / Scaffolded
- P4
- Risk Layer
- UQ + OOD + Conformal + Physics gate
- Partial / Scaffolded
- P5
- OPF Repair
- Principled network-aware repair mechanism
- Designed / Partial
- P6
- Evaluation
- Safety, latency, coverage, calibration metrics
- In Progress
- P7
- Dashboard
- Operator- fac
- i
- ng results and auditability
- Important:
-  Phase 1 is the 
- truth-generating foundation
-  for everything else. The architecture stayed the same while implementation emphasis changed — more effort moved into Phase 1 to reduce risk for all later phases.
- Partial
- ‹#›

## Slide 16: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 5
- Implemented
- Phase 1
- ‹#›

## Slide 17: IMPLEMENTED PHASE 1

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=34

- IMPLEMENTED PHASE 1
- Phase 1 — The Implemented Backbone
- What Phase 1 Already Does
- Feeder Construction
- Builds the electrical network model
- EV Injection
- Injects charging demand into the grid
- Scenario Generation
- Creates diverse test scenarios
- AC Power Flow
- Runs physics-based simulation
- Stress Scoring
- Quantifies grid impact
- Export & Dashboard
- Produces usable outputs
- Implementation Status
- Phase 1 is a 
- fully implemented offline physics lab
-  that already creates 
- electrical truth 
- for the project. It is not just an early sketch — it is the implemented backbone that builds feeder scenarios, injects EV load, runs AC power flow, scores the result, and produces usable outputs.
- ‹#›

## Slide 18: IMPLEMENTED PHASE 1

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=42

- IMPLEMENTED PHASE 1
- Demo 1 — Current Operational Backbone
- What the Demo Proves
- The pipeline runs 
- end-to-end
- Outputs are 
- visible and interpretable
- Grid stress can be 
- visualized
- Dashboard-ready
-  results already exist
- Demo Significance
- This demo is 
- not the final digital twin
- . It proves that the 
- current operational backbone 
- already exists and works.
- The significance is not that it is final, but that the 
- physics-and-output core
-  is already real.
- Dashboard Preview
- Feeder View
- Network topology
- Stress Charts
- Loading over time
- Violations
- Safety alerts
- Export Data
- CSV/JSON output
- ‹#›

## Slide 19: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 6
- Realism Gap 
- and Hybrid Direction
- ‹#›

## Slide 20: REALISM GAP AND HYBRID DIRECTION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=28

- REALISM GAP AND HYBRID DIRECTION
- The Realism Gap
- The Core Issue
- The issue is 
- not computation
- . The issue is 
- realism
- .
- Synthetic Grid
- Benchmark feeder lacks same-geography grounding
- Weak Context
- EV injection lacks real depot operational data
- Locality Gap
- Weak same-geography story limits credibility
- The Result
- Technically 
- strong
-  but not yet 
- context-rich enough 
- . The backbone is not weak because it cannot compute. It is weak because its 
- realism story
-  is not yet strong enough.
- ‹#›

## Slide 21: REALISM GAP AND HYBRID DIRECTION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=38

- REALISM GAP AND HYBRID DIRECTION
- The Strategic Pivot
- Old Strategy
- Benchmark feeder
- Synthetic or weakly contextualized demand
- Result:
-  Strong physics, weak locality
- New Strategy
- SimBench
- + Optimise Prime
- + UKPN
- Result:
-  Physics + Context
- The Goal
- Preserve physics validity
-  while 
- increasing contextual realism
- Key Principle:
-  We are not replacing computation with context. We are 
- enriching computation with context 
- .
- ‹#›

## Slide 22: REALISM GAP AND HYBRID DIRECTION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=30

- REALISM GAP AND HYBRID DIRECTION
- The Merge Layer
- Connecting Behavior to Context
- Optimise Prime
- Tells us
- what the depot
- is doing
- UKPN
- Tells us
- what kind of local
- grid world it
- belongs to
- Merge Layer
- Builds
- a contextualized
- site
- representation
- The Merge Layer's Role
- The merge layer converts 
- two strong but incomplete realities
-  into one 
- usable contextualized representation 
- . This bridge is necessary before feeder execution.
- ‹#›

## Slide 23: REALISM GAP AND HYBRID DIRECTION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=37

- REALISM GAP AND HYBRID DIRECTION
- SimBench Stays. Context Changes It.
- SimBench remains the 
- execution backbone
- . The merged context is 
- applied back to SimBench 
- to improve realism.
- What Context Improves
- Input Realism
- More realistic demand profiles
- Placement Logic
- Better EV location on feeder
- Interpretation Quality
- Stronger explanation of results
- Same-Geography Credibility
- UK-contextualized evaluation
- The Result
- A 
- contextualized hybrid workflow
-  — not a fully reconstructed exact public feeder twin.
- We are not throwing SimBench away. We are using the merged context to 
- strengthen it 
- .
- Contextualizing, not replacing
- ‹#›

## Slide 24: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 7
- Current Outputs 
- and API Boundary
- ‹#›

## Slide 25: CURRENT OUTPUTS AND API BOUNDARY

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=45

- CURRENT OUTPUTS AND API BOUNDARY
- Current vs Contextualized Outputs
- Current Outputs
- Scenario results
- Solver outputs
- Stress scores
- Dashboard artifacts
- From the offline lab
- Contextualized Outputs
- Stronger locality
- Depot-grounded interpretation
- Before/after comparison
- More defensible evaluation
- Enhanced with context
- Current Build Status
- Backbone exists
- Context logic exists
- Integration is the strengthening step
- Principle:
-  Grounding before acceleration 
- . The immediate continuation is to stabilize the contextualized truth pipeline before moving aggressively into later AI layers.
- ‹#›

## Slide 26: CURRENT OUTPUTS AND API BOUNDARY

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=40

- CURRENT OUTPUTS AND API BOUNDARY
- Backend / API Flow
- The Grid-Side Contract
- EV Side Sends
- Charging request /
- schedule object
- site_id, time_step, power_request
- Grid Side Does
- Validate → Contextualize → Build scenario → Evaluate
- Grid Side Returns
- Verdict + explanation + risk + later repair
- safe / near-risky / unsafe
- The API is the Contract
- The API is 
- not just data transport
- . It is the contract that translates 
- charging intent 
- into 
- grid-evaluable electrical scenarios 
- .
- Validate
- Contextualize
- Evaluate
- ‹#›

## Slide 27: CURRENT OUTPUTS AND API BOUNDARY

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=30

- CURRENT OUTPUTS AND API BOUNDARY
- Demo 2 — The Contextualized Direction
- Demo 1 Proved
- The backbone
- exists
- Demo 2 Shows
- How that backbone
- evolves with context
- What Changes
- Stronger Interpretation
- Better explanation of results
- Better Locality
- UK-grounded evaluation
- Better Realism Story
- More defensible outputs
- The first demo proved the current backbone. This second demo is about how that backbone 
- evolves
-  once realism and context are brought in. Even if shown as a comparative preview, its role is to prove 
- meaningful architectural progress 
- .
- ‹#›

## Slide 28: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 8
- Evaluation Progress and Comparative Plan
- ‹#›

## Slide 29: EVALUATION PROGRESS AND 

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=16

- EVALUATION PROGRESS AND 
- COMPARATIVE
-  PLAN
- Evaluation Status Against Planned Metrics
- Offline lab is operational and reproducible
- AC power-flow reference outputs are available
- Voltage and thermal margins are extracted
- Stress scores and feasibility flags are generated
- Dashboard/export artefacts are available
- Boundary-focused scenario generation is defined
- Current Evaluation Progress
- Comparative Plan
- Case families:
-  Nominal, Boundary, Shifted/OOD
- Baselines:
-  Physics reference, Heuristic baseline, Later surrogate baseline
- Metrics:
-  False-safe rate, False-alarm rate, CAUTIOUS / escalation rate, Calibration coverage, p50 / p95 latency, Repair usefulness
- Current stage:
-  strong offline verification and export foundation
- Next stage:
-  formal comparative evaluation across scenarios, baselines, and safety metrics
- ‹#›

## Slide 30: 0

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 0
- 9
- Time 
- Plan, 
- Ownership, 
- and Next Steps
- ‹#›

## Slide 31: TIME PLAN, OWNERSHIP, AND NEXT STEPS

Layout: DEFAULT | images=2 | pictures=2 | charts=0 | tables=0 | shapes=4

- TIME PLAN, OWNERSHIP, AND NEXT STEPS
- Gantt Chart
- ‹#›

## Slide 32: TIME PLAN, OWNERSHIP, AND NEXT STEPS

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=1 | shapes=5

- TIME PLAN, OWNERSHIP, AND NEXT STEPS
- Task Ownership and Division of Work
- Workstream / Main Responsibility
- Owner
- Repository setup, reproducible environment, feeder preparation
- Raya + Youssef
- EV trace preprocessing and scenario building
- Youssef + Raya 
- AC power-flow labeling and constraint-margin generation
- Youssef 
- Dataset packaging and export structure
- Raya + Youssef
- GNN baseline, safety policy, minimal physics check, API skeleton
- Raya + Youssef
- Ensemble/calibration support
- Raya + Youssef
- Monitoring, audit logging, UI prototype, offline test execution
- Raya
- Thesis writing, final packaging, proofreading
- Raya + Youssef
- Table 1: 
- Adapted from Table 7.1 in the project thesis.
- ‹#›

## Slide 33: 10

Layout: DEFAULT | images=2 | pictures=1 | charts=0 | tables=0 | shapes=5

- 10
- Conclusion
- ‹#›

## Slide 34: CONCLUSION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=25

- CONCLUSION
- Key Takeaways
- 1
- Phase 1 Delivered
- A 
- real benchmark-feeder evaluation backbone
-  that already creates electrical truth
- 2
- Key Limitation Discovered
- The 
- realism and context gap
-  — technically strong but not yet context-rich enough
- 3
- Chosen Response
- A 
- contextualized hybrid strategy
- : 
- SimBench + Optimise Prime + UKPN
- Our main achievement is not only that the system runs, but that we now have both a 
- functioning benchmark-feeder backbone
-  and a 
- defensible path
-  to strengthen its realism.
- ‹#›

## Slide 35: CONCLUSION

Layout: DEFAULT | images=0 | pictures=0 | charts=0 | tables=0 | shapes=33

- CONCLUSION
- Key References
- Project Report
- Core technical documentation
- Optimise Prime Guidance
- Dataset documentation and WS2 details
- Build-Plan Document
- Phase architecture and roadmap
- Implementation Artifacts
- Dashboard evidence and notebook exports
- Technical References
- SimBench benchmark suite, pandapower power flow solver, and related grid modeling tools
- These are the main evidence sources behind the presentation. Full reference list available in the project documentation.
- ‹#›

## Slide 36: Thank You

Layout: DEFAULT | images=1 | pictures=1 | charts=0 | tables=0 | shapes=5

- Thank You
- Questions?

## Slide 37: Deployment link

Layout: DEFAULT | images=1 | pictures=0 | charts=0 | tables=0 | shapes=3

- Deployment link
- ‹#›

# Presentation_Template.pptx

Slides: 17 | Size: 721,151 bytes | Dimensions: {'cx': 12192000, 'cy': 6858000, 'aspect': 1.778}

## Slide 1: Main Grad Presentation Topics

Layout: Title Slide | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- Main Grad Presentation Topics
- Computer Systems Engineering
- MSA University
- Fall 2023

## Slide 2: Main Topics for the presentation 

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- Main Topics for the presentation 
- Problem Definition
- Aim 
- Objectives 
- Industrial partner
- Literature Review
- Proposed system: Block Diagram, Flowchart & System Specifications
- Contributions & Uniqueness
- Testing procedures 
- Cost Analysis 
- Timetable 
- Limitations and Challenges
- Conclusions
- Publications 

## Slide 3: 1- Problem Definition 

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 1- Problem Definition 
- Example: Car Black Box Project
- Problem: Lack of Evidence

## Slide 4: 2- Aim

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 2- Aim
- A research aim describes the main goal or the overarching purpose of your research project.
- Example: Car Black Box Project
- Objective: System to record events

## Slide 5: 3- Project Objectives 

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 3- Project Objectives 
- Where a research aim specifies what your study will answer, research objectives specify how your study will answer it
- They divide your research aim into several smaller parts, each of which represents a key section of your research project
- Example: Car Black Box Project
- Objective: Measuring certain parameters
- Objectives should be clear and measurable so that we can evaluate the performance of the proposed system through testing

## Slide 6: 4. Industrial partner

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=3

- 4. Industrial partner
- It is mandatory to have an 
- industrial partner 
- for your project who is not necessarily a sponsor.
- The industrial partner helps you in determining the business/system requirements of the proposed system and can also judge the quality of the project and its fulfillment of the industrial need for which it is developed. 
- You will need to provide evidence of all communications and meetings. 
- 6

## Slide 7: 5- Brief Review of Literature

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 5- Brief Review of Literature
- Good indication of good research 
- Should cover the literature (more preferably, the recent literature over the past 5 years)

## Slide 8: 6- Proposed system: Methodology

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 6- Proposed system: Methodology
- Example: Car Black Box Project
- Methods: 
- Image processing or
- Sensors & microcontroller-based design

## Slide 9: 6- Proposed system: Block diagram & Flowchart

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 6- Proposed system: Block diagram & Flowchart
- Explain functions of modules
-  Why do you select such modules
-  Again: good research leads to good answers!

## Slide 10: 6- Proposed system: System Specifications

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 6- Proposed system: System Specifications
- Why do you select such specifications?
- Good research leads to good answers!
- Demonstrate system parameters, values, and ranges linked to the main objectives of the system to tackle the problem in hand 

## Slide 11: 7- System Uniqueness (Originality)

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 7- System Uniqueness (Originality)
- What are the main contributions?!
- Students should clearly show the technical contribution and uniqueness of his/her project.

## Slide 12: 8- Proposed Testing Procedures

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 8- Proposed Testing Procedures
- Software testing:
- Unit/Component
- Integration 
- System 
- Hardware testing:
- Simulation
- Real system 
- State any expected challenges (reasons!)
- Comparative analysis should be against recent systems (in the last 5 years)

## Slide 13: 9- Cost Analysis

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 9- Cost Analysis
- This is very important, from an economical point of view.
- Prototype cost analysis (in $USD)
- Comparison between yours and the others is a MUST!

## Slide 14: 10- Accurate Timetable

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 10- Accurate Timetable
- Dedicate one slide to show clearly the tasks and work assigned to each student in the team.
- The exact time specified for each task 
- Both accomplished & remaining tasks
- Gantt chart is another way to present the time plan. 
- Important slide that needs to be included in all presentations (and thesis)

## Slide 15: 11- Limitations and Challenges

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 11- Limitations and Challenges
- Students should clearly reflect and share the limitations and challenges they face through the implementation of the project
- and how they overcome these challenges.

## Slide 16: 12- Conclusion

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 12- Conclusion
- Just brief statements on problem definition, objectives  in different way and finally target results 
- Only system results with respect to the others!!

## Slide 17: 13- Publications

Layout: Title and Content | images=0 | pictures=0 | charts=0 | tables=0 | shapes=2

- 13- Publications
- Paper 1
- …
