# Full Thesis / Project Consistency Audit

Audit date: 2026-06-16  
Requested path: `docs/external_inputs/main.pdf`  
Visible restored thesis file: `docs/external_inputs/Thesis.pdf`  
Audited file SHA256: `9ab1ab46b08432edd8f49833689da24cb8c67eec0229113df124bf112c4124a6`  
Page count: 199  
Extracted text: `docs/latex/grid_ev_advisory_final_technical_report/review/thesis_pdf_extracted_page_lines.txt`

## Scope Correction

This audit uses a **future-state thesis consistency lens**.

The thesis is being written ahead of the final implementation deadline. Therefore, this review does **not** treat "not implemented locally yet" as a contradiction by itself. A thesis statement is acceptable if it matches the agreed final system design, the implementation roadmap, and the project concept, even if the corresponding worker fleet, final training run, or final deployment step is still in progress.

This revised audit keeps only findings that are still relevant under that framing:

- internal thesis contradictions;
- table, caption, and reference mismatches;
- terminology that conflicts with the agreed architecture;
- wording that could misrepresent the final project concept;
- claims that should be scoped more precisely even in the final finished system;
- grammar/readability issues that should be corrected before submission.

This audit intentionally removes or demotes findings whose only basis was "this is not finished today".

## Method

The PDF was extracted with PyMuPDF into page-line anchored text. The extracted thesis was cross-checked against the current project architecture, implementation records, notebooks, OPF workflow plans, dashboard plans, and advisory-service design. Current implementation status was used only to identify likely wording drift, not to reject future-state thesis claims.

## Overall Assessment

The thesis is directionally aligned with the project. Its high-level story matches the final system we agreed on:

- V3/V3 empirical balanced data are the core data sources.
- The project is a grid-side advisory digital twin, not an EV-side charger dispatch product.
- The main model target is PF/OPF-aware grid-response assessment, not demand forecasting.
- The runtime should combine surrogate prediction, UQ/OOD gates, policy checks, and advisory/counter-offer logic.
- OPF repair is solver-backed and validation-aware, but it should not be described as guaranteed universal repair.
- EV-side RL remains a separate project boundary connected through APIs.

The remaining issues are mostly precision problems: table-number drift, overloaded terminology, primary-class versus subclass balance, and wording that could make a reader think the runtime does something different from the agreed final architecture.

## Findings

### Finding 1: Chapter 5 table numbers and captions are internally swapped

Severity: High  
PDF locations:

- page 137, lines 37-40
- page 138, line 1
- page 142, lines 11-14
- page 143, line 1
- list of tables page 17, lines 49-51

Issue:

The prose introduces one table, while the caption on the next page identifies the other table.

On page 137, the thesis says:

```text
Table 5.4 reports the available model-comparison evidence.
```

But page 138 says:

```text
Table 5.4: Implemented UQ/OOD gate and advisory policy controls.
```

Then page 142 says:

```text
Table 5.5 summarises the implemented UQ/OOD and policy-control conditions...
```

But page 143 says:

```text
Table 5.5: Surrogate Model Comparison with Safety Metrics
```

Why this is a real contradiction:

This is independent of implementation progress. The thesis internally contradicts itself. The table references, captions, and List of Tables must agree.

Recommended correction:

Use one consistent order:

- Table 5.4: Surrogate Model Comparison with Safety Metrics
- Table 5.5: Implemented UQ/OOD Gate and Advisory Policy Controls

or keep the physical table order and change the prose references accordingly.

### Finding 2: Runtime physical-assessment terminology conflicts with the agreed final architecture

Severity: High  
PDF locations:

- page 91, lines 23-24
- page 92, lines 35-36
- page 93, lines 44-48
- page 95, lines 10-21
- page 106, lines 34-38
- page 107, lines 12-23
- page 108, lines 18-45
- page 123, lines 3-15

Issue:

The thesis uses terms such as physical assessment, AC-PF validation, solver-backed evidence, physical evidence, and physics gate close together. In the agreed final architecture, these are related but not identical components.

The intended final architecture is:

- offline PF labels use pandapower-backed AC-PF;
- OPF repair candidates are accepted only after validation-aware checks, including post-repair AC-PF validation where applicable;
- the runtime advisory path primarily orchestrates surrogate prediction, UQ/OOD gates, policy gates, audit, and counter-offer logic;
- a runtime physics gate is a conservative decision-control layer over model/evidence fields, not automatically the same as a fresh 48-step AC-PF solve for every API request.

Why this is a real contradiction:

Even after full implementation, the thesis should not collapse all of these into one phrase. If it says every runtime advisory request is itself a pandapower-backed AC-PF validation, that changes the project architecture from "surrogate advisory system with physical gates" into "online solver service". That is not the design we have been following.

Recommended correction:

Add a terminology note:

```text
In this project, "AC-PF physical labels" refer to offline pandapower solver outputs, "post-repair AC-PF validation" refers to solver validation of repair candidates, and "runtime physics gate" refers to conservative runtime checks applied to model/evidence fields. These components support the same safety case, but they are not identical execution paths.
```

Use this replacement where the thesis currently implies live solver execution inside every runtime request:

```text
The project contains pandapower-backed AC-PF workflows for offline physical labelling and validation, and OPF repair workflows validate accepted repair labels through solver-backed post-control checks. The runtime advisory service is the orchestration layer: it builds model-facing features, executes the active model when available and schema-compatible, applies UQ/OOD controls, applies policy and physics gates, and records auditable advisory decisions.
```

### Finding 3: Dataset balance wording should explicitly mean primary-class balance, not subclass-perfect balance

Severity: Medium  
PDF locations:

- page 133, lines 109-113
- page 134, lines 1-4
- page 155, lines 22-27

Thesis text:

```text
The accepted static and temporal evidence bases enforce an intentional balance across SAFE, NEAR, and VIOLATION classes.
```

Assessment:

This is correct for the primary class target. The issue is that the project also uses a subclass taxonomy such as SAFE-1/2/3, NEAR-1/2/3, and VIOLATION-1/2/3. Without an explicit caveat, a reader may assume subclass-perfect balance, which is not the intended claim.

Why this is a real contradiction:

The final dataset strategy balances primary SAFE/NEAR/VIOLATION classes. It does not require or promise equal subclass coverage, especially because available clean SAFE rows are concentrated in SAFE-2. Calling the dataset "balanced" without scoping the word can conflict with the subclass taxonomy.

Recommended addition:

```text
This balance is a primary-class balance. It does not imply complete subclass balance across SAFE-1/2/3, NEAR-1/2/3, and VIOLATION-1/2/3. Subclass coverage is retained as diagnostic metadata and future improvement evidence, not as the main acceptance target for the thesis dataset.
```

### Finding 4: Accepted manifest count needs a benchmark-run scope note

Severity: Medium  
PDF location: page 133, lines 19-25 and 43-65  
Project area: data lake and temporal training evidence.

Thesis text:

```text
Temporal sequences: 62,826
Temporal SAFE sequences: 20,942
Temporal NEAR sequences: 20,942
Temporal VIOLATION sequences: 20,942
```

Assessment:

The accepted strict primary-balanced manifest count is consistent with the project plan and accepted dataset design. The issue is not that the number is false. The issue is that model metrics may be produced from a run-specific filtered/cache-visible subset or capped training/evaluation pass.

Why this is a real contradiction:

If the thesis places accepted-manifest counts next to model benchmark results without a scope note, a reader may infer that every metric was measured over the entire accepted manifest. That is not necessarily the same thing as the configured benchmark run.

Recommended addition under Table 5.3:

```text
The 62,826 temporal sequences refer to the accepted strict primary-class-balanced manifest. Individual benchmark runs may filter this manifest according to locally visible roots, cache availability, and configured train/evaluation caps; model metrics should therefore be interpreted using the run-specific manifest and cap settings.
```

### Finding 5: EV-side compatibility should be described as API-boundary compatibility

Severity: Medium  
PDF location: page 156, lines 8-12  
Project area: EV-side integration boundary.

Thesis text:

```text
EV-side client compatibility
```

Issue:

The final project concept has two sides:

- the grid-side digital twin and advisory service;
- the EV-side scheduling/RL system, treated as a separate project that integrates through APIs.

The thesis should not imply that the grid-side project fully implements or trains the EV-side client/agent unless that is explicitly added as a separate measured system.

Why this is a real contradiction:

The phrase "EV-side client compatibility" can be read as real end-to-end EV-side application/RL integration. The agreed architecture is API-boundary integration: the EV-side system can send schedules and consume constraints/counter-offers.

Recommended replacement:

```text
EV-side API-boundary compatibility
```

or:

```text
compatibility with the external EV-side request/response contract
```

### Finding 6: Dashboard/station-session language needs to preserve the project boundary

Severity: Medium  
PDF locations:

- page 94, lines 13-25
- page 98, lines 5-19
- page 120, lines 26-44
- page 156, lines 8-12

Issue:

The dashboard is part of the final project. The problem is only the possible interpretation that it contains a complete real per-vehicle station/session replay ledger.

Agreed final architecture:

- the dashboard shows operator-facing advisory evidence, source status, grid stress, schedule assessment, and audit records;
- the station/session level remains a bridge between grid scenarios and EV-side scheduling requirements unless a normalized real station/session ledger is explicitly generated and validated;
- dashboard views should label whether data comes from physical PF evidence, empirical-balanced training evidence, runtime fixture, or live API/audit output.

Why this is a real contradiction:

If the thesis describes station/session panels as fully real operational EV telemetry without a validated ledger, it conflicts with the agreed separation between grid-side advisory and EV-side scheduling.

Recommended addition:

```text
Dashboard-facing integration is part of the final grid-side system. Station-level views should be interpreted as advisory/source-trace views over PCC, scenario, station, or schedule metadata unless a normalized real station/session ledger is explicitly populated and validated.
```

### Finding 7: OPF repair wording should not imply universal repair success

Severity: Medium  
PDF locations:

- page 144, lines 13-16
- page 145, lines 18-32
- page 146, lines 94-115
- page 147, lines 1-4
- page 156, lines 3-7

Assessment:

The thesis mostly handles this correctly. Keep the cautious language.

Why this still matters:

The final OPF design deliberately includes statuses such as solved, post-PF infeasible, relaxation failed validation, formulation not applicable, no controllable EV, and no action needed. A repair workflow that always repairs violations would contradict the OPF contract.

Recommended wording to preserve/add:

```text
The OPF repair workflow attempts a grid-feasible schedule revision. It may return solved, repaired, unrepaired, infeasible, or formulation-not-applicable statuses. Only post-validation-passing solved rows are valid as regression labels.
```

### Finding 8: OPF result tables should identify whether cases are canary, engineering batch, or full production label run

Severity: Medium  
PDF location: page 146, lines 1-92  
Project area: OPF repair evidence.

Issue:

The thesis can present OPF evidence as final-system evidence if the cases are clearly scoped. The issue is traceability. Case labels such as scenario-family names are useful, but they should be tied to run type and artifact identity.

Why this is a real contradiction:

The OPF workflow is designed around auditable labels, failure taxonomy, source roots, and scenario IDs. If a table gives only narrative case names, it undercuts the project's own traceability concept.

Recommended addition:

Add one of the following:

- `run_scope`: canary / engineering batch / full label run
- `source_artifact`
- `scenario_id`
- `secondary_area_id`
- `root_id`
- `solver_status_detail`

If table width is a problem, put the detailed identifiers in an appendix and reference them from the main table.

### Finding 9: "AC-OPF-aware" is correct; avoid changing it to a stronger false claim

Severity: Guardrail  
PDF locations:

- title
- page 3, lines 15-22
- page 7, lines 38-53

Assessment:

The phrase "AC-OPF-aware Runtime System" is appropriate. It matches the final architecture: solver-backed OPF labels and repair evidence inform a runtime advisory system.

Guardrail:

Do not change this into:

```text
global nonlinear AC OPF optimizer for all schedules
```

or:

```text
guaranteed globally optimal AC OPF labels for every all48 scenario
```

Preferred precise wording:

```text
single-step pandapower AC OPF evidence and scalable all48 radial branch-flow SOCP relaxation, with accepted labels validated through nonlinear AC-PF/post-control checks
```

### Finding 10: "Client compatibility" and "production deployment" should not imply utility-grade authority

Severity: Low  
PDF locations:

- page 92, lines 23-29
- page 94, lines 35-45
- page 152, lines 1-10
- page 155, lines 1-6
- page 156, lines 12-19

Assessment:

The thesis mostly preserves this boundary. Keep it.

Recommended guardrail:

The final system can be described as a research-grade advisory prototype or thesis-grade digital twin. Avoid wording that implies:

- certified utility operation;
- live SCADA control authority;
- automatic charger dispatch;
- production cybersecurity certification;
- guaranteed approval of schedules without operator/policy gates.

### Finding 11: Chapter 5 table placement makes the evaluation flow harder to read

Severity: Low  
PDF locations:

- page 137, lines 31-41
- page 138, lines 1-98
- page 139, lines 20-37
- page 143, lines 1-130

Issue:

The thesis introduces model comparison, then shows the UQ/OOD table, then returns to model interpretation, then shows the model table. Even after fixing numbering, this flow is easy to misread.

Recommended correction:

Either move the model comparison table directly after the model-comparison prose or introduce the UQ/OOD table before the model comparison text.

### Finding 12: Grammar issue: "These cases do not indicates"

Severity: Low  
PDF location: page 141, lines 1-3

Text:

```text
These cases do not indicates outright violations...
```

Correction:

```text
These cases do not indicate outright violations...
```

### Finding 13: Grammar issue: "These capabilities demonstrates"

Severity: Low  
PDF location: page 152, lines 28-32

Text:

```text
These capabilities demonstrates the implemented research-grade advisory artefact...
```

Correction:

```text
These capabilities demonstrate the implemented research-grade advisory artefact...
```

### Finding 14: Grammar/style issue: "The dataset and artefact evaluation confirms"

Severity: Low  
PDF location: page 155, lines 22-27

Text:

```text
The dataset and artefact evaluation confirms...
```

Recommended correction:

```text
The dataset and artefact evaluations confirm...
```

or, if treating it as one compound evaluation:

```text
The dataset-and-artefact evaluation confirms...
```

## Removed From The Previous Audit Scope

The previous audit incorrectly treated some future-state thesis claims as problems because the local implementation was not fully complete at the time of review. Under the corrected thesis deadline framing, the following are **not contradictions by themselves**:

- OPF worker fleet still running or not fully aggregated locally.
- Final OPF labels still being generated.
- Final model promotion still pending while models are training.
- Docker/release packaging still moving after thesis text generation.
- Runtime examples being written in final-system style, if they are clearly contract examples or will be backed by final audit IDs before submission.
- Worker-package implementation details still being hardened, as long as the thesis does not claim a different algorithm or architecture.

These may remain project-management tasks, but they should not be listed as thesis contradictions unless the wording conflicts with the final agreed system.

## Priority Fix List

1. Fix Table 5.4 / Table 5.5 numbering and caption order.
2. Add the physical-assessment terminology note separating offline AC-PF labels, OPF post-validation, and runtime physics gates.
3. Scope dataset balance as primary-class balance, not subclass-perfect balance.
4. Add a note distinguishing accepted manifest counts from run-specific benchmark/cap counts.
5. Replace "EV-side client compatibility" with "EV-side API-boundary compatibility".
6. Preserve the dashboard/station-session boundary unless a normalized real station/session ledger is included.
7. Add OPF table traceability columns or appendix mapping from case labels to scenario/root/artifact IDs.
8. Fix the three grammar issues.

## Bottom Line

With the corrected future-state scope, the thesis is broadly aligned with the project. The main problems are not "this is not implemented yet"; the main problems are precision and traceability:

- table references are swapped;
- physical-assessment terms are overloaded;
- balance needs to be explicitly primary-class balance;
- temporal counts need a manifest-versus-run caveat;
- EV-side and dashboard wording need to preserve the system boundary.

Fixing these will make the thesis match the final project concept without weakening the forward-looking implementation narrative.
