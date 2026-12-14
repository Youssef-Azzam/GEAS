# Final Presentation Sections 6-9 Mockup

This file is a generation-ready mockup for slides 28-40. It includes exact slide text, visual intent, generated asset paths, and source references.

## Generated Assets

- `divider_contributions`: `assets/slide28_divider_contributions.png`
- `contributions_uniqueness`: `assets/slide29_contributions_uniqueness.png`
- `divider_testing`: `assets/slide30_divider_testing.png`
- `testing_procedure_flow`: `assets/slide31_testing_procedure_flow.png`
- `benchmark_results_table`: `assets/slide32_benchmark_results_table.png`
- `safety_testing_matrix`: `assets/slide33_safety_testing_matrix.png`
- `divider_cost_timetable`: `assets/slide34_divider_cost_timetable.png`
- `cost_analysis`: `assets/slide35_cost_analysis.png`
- `timetable_gantt`: `assets/slide36_timetable_gantt.png`
- `divider_limitations`: `assets/slide37_divider_limitations.png`
- `limitations_matrix`: `assets/slide38_limitations_matrix.png`
- `future_work_roadmap`: `assets/slide39_future_work_roadmap.png`
- `conclusion_flow`: `assets/slide40_conclusion_flow.png`

## Slides

### Slide 28 -- Contributions & Uniqueness

**Layout:** `divider`

**Divider number:** `6`

**Exact on-slide content:**

- Section divider

**Visual direction:** Section divider with section number 6 and title.

**Generated visual asset:** `assets/slide28_divider_contributions.png`

![divider_contributions](assets/slide28_divider_contributions.png)

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 29 -- Contributions & Uniqueness

**Layout:** `cards`

**Exact on-slide content:**

- Physics-labeled schedule assessment
- 48-step temporal surrogate screening
- UQ/OOD safety gates
- OPF-aware counter-offer pathway
- API + dashboard audit trail

**Visual direction:** Five contribution cards matching the exact contribution bullets.

**Generated visual asset:** `assets/slide29_contributions_uniqueness.png`

![contributions_uniqueness](assets/slide29_contributions_uniqueness.png)

**Presenter notes:**

- The contribution is not a single model. It is the integrated chain from schedule proposal to physics labels, surrogate prediction, safety gates, counter-offer constraints, and auditable operator evidence.
- The system is grid-side advisory infrastructure. It gives an EV-side optimizer constraints and evidence instead of directly dispatching chargers.

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 30 -- Testing Procedures and Results

**Layout:** `divider`

**Divider number:** `7`

**Exact on-slide content:**

- Section divider

**Visual direction:** Section divider with section number 7 and title.

**Generated visual asset:** `assets/slide30_divider_testing.png`

![divider_testing](assets/slide30_divider_testing.png)

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 31 -- Testing Procedure

**Layout:** `flow`

**Exact on-slide content:**

- Input scenarios
- AC-PF / OPF truth labels
- Train / validation / area-held-out test
- Model prediction
- Safety gate evaluation
- Post-repair AC-PF validation

**Visual direction:** Left-to-right testing pipeline from scenarios to post-repair validation.

**Generated visual asset:** `assets/slide31_testing_procedure_flow.png`

![testing_procedure_flow](assets/slide31_testing_procedure_flow.png)

**Presenter notes:**

- The test procedure follows the same safety chain as the intended runtime system.
- Area-held-out testing is important because the model must generalize across feeders and not memorize one secondary area.

**Source references:**

- `docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 32 -- Benchmark Results

**Layout:** `table`

**Exact on-slide content:**

- Use the benchmark table with false-safe rate as a first-class safety metric.
- Best measured false-safe among the shown temporal models: EdgeTemporalPFNet = 0.3012.
- Best measured line-loading MAE among the shown temporal models: GConvGRU / T-GCN = 5.2507.
- Persistence and time-index baselines have false-safe rate 1.0000 and are not acceptable as approval models.

**Visual direction:** Benchmarked model table with false-safe rate highlighted.

**Generated visual asset:** `assets/slide32_benchmark_results_table.png`

![benchmark_results_table](assets/slide32_benchmark_results_table.png)

**Presenter notes:**

- Lower false-safe rate is better because a false-safe output means the model says the schedule is safe when the physical class is not safe.
- The temporal GNNs improve the safety metrics substantially over naive baselines, but the raw model is still not enough for autonomous approval.

**Source references:**

- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`

### Slide 33 -- Safety Testing

**Layout:** `matrix`

**Exact on-slide content:**

- Voltage prediction
- Line loading prediction
- Violation recall
- False-safe rate
- Area-held-out generalisation
- UQ/OOD rejection behaviour

**Visual direction:** Safety testing matrix showing the item, safety question, and evidence metric.

**Generated visual asset:** `assets/slide33_safety_testing_matrix.png`

![safety_testing_matrix](assets/slide33_safety_testing_matrix.png)

**Presenter notes:**

- Safety testing is broader than regression error. A model can have good average error and still be unsafe if it misses violations.
- UQ and OOD gates are kept in the testing story because final approval must be conservative under unfamiliar schedules or feeders.

**Source references:**

- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/uq_calibration.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/ood_groups.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex`

### Slide 34 -- Cost Analysis and Timetable

**Layout:** `divider`

**Divider number:** `8`

**Exact on-slide content:**

- Section divider

**Visual direction:** Section divider with section number 8 and title.

**Generated visual asset:** `assets/slide34_divider_cost_timetable.png`

![divider_cost_timetable](assets/slide34_divider_cost_timetable.png)

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 35 -- Cost Analysis

**Layout:** `comparison`

**Exact on-slide content:**

- Prototype cost: open-source tools, local development, research-grade dashboard/API, and development/validation time.
- Deployment cost: cloud/server hosting, cybersecurity, utility data integration, monitoring, and maintenance.
- Main practical cost driver in the prototype is engineering time, data management, and validation rather than software licensing.

**Visual direction:** Two-column cost analysis separating prototype cost and deployment cost.

**Generated visual asset:** `assets/slide35_cost_analysis.png`

![cost_analysis](assets/slide35_cost_analysis.png)

**Presenter notes:**

- The prototype deliberately uses an open-source research stack: Python, pandapower, CVXPY, PyTorch, FastAPI, and dashboard tooling.
- A utility deployment would move cost into integration, security, monitoring, data access, and operational certification.

**Source references:**

- `docs/obsidian/smart_grid_ev_load_integration_rebuild/42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md`
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 36 -- Timetable

**Layout:** `timeline`

**Exact on-slide content:**

- Literature + scope
- Dataset + AC-PF labels
- OPF repair labels
- Surrogate modelling
- UQ/OOD gates
- API + dashboard
- Testing + thesis writing

**Visual direction:** Gantt chart showing overlapping project workstreams.

**Generated visual asset:** `assets/slide36_timetable_gantt.png`

![timetable_gantt](assets/slide36_timetable_gantt.png)

**Presenter notes:**

- The timetable should be shown as overlapping workstreams because labeling, training, API development, dashboard work, and thesis writing were not strictly serial.
- OPF labeling and final model training can run while API/dashboard/thesis work continues.

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/39_Phase2_To_Finish_Grid_EV_Advisory_Project_Plan.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 37 -- Limitations, Future Work, and Conclusion

**Layout:** `divider`

**Divider number:** `9`

**Exact on-slide content:**

- Section divider

**Visual direction:** Section divider with section number 9 and title.

**Generated visual asset:** `assets/slide37_divider_limitations.png`

![divider_limitations](assets/slide37_divider_limitations.png)

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 38 -- Limitations and Challenges

**Layout:** `matrix`

**Exact on-slide content:**

- Representative feeders, not full utility deployment
- Surrogate validity limited by training distribution
- OOD schedules require rejection or caution
- Counter-offers are advisory, not charger dispatch
- Prototype not utility-certified

**Visual direction:** Limitations matrix linking each boundary to its handling approach.

**Generated visual asset:** `assets/slide38_limitations_matrix.png`

![limitations_matrix](assets/slide38_limitations_matrix.png)

**Presenter notes:**

- The limitations should be presented as controlled engineering boundaries, not weaknesses hidden from the examiner.
- The system is designed to reject or escalate outside-support cases instead of returning a confident unsafe approval.

**Source references:**

- `docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/ood_groups.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 39 -- Future Work

**Layout:** `roadmap`

**Exact on-slide content:**

- More real feeder data
- Larger-scale deployment testing
- Real-time smart meter integration
- Stronger cyber/security layer
- Full EV-side closed-loop integration

**Visual direction:** Future-work roadmap from data expansion to EV-side closed-loop integration.

**Generated visual asset:** `assets/slide39_future_work_roadmap.png`

![future_work_roadmap](assets/slide39_future_work_roadmap.png)

**Presenter notes:**

- Future work extends the same architecture rather than replacing it: more data, stronger deployment validation, live telemetry, stronger security, and deeper EV-side integration.

**Source references:**

- `docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/43_EV_Side_MaskablePPO_Grid_API_Integration_Plan.md`
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 40 -- Conclusion

**Layout:** `summary`

**Exact on-slide content:**

- This project built a grid-side EV advisory digital twin that translates proposed 48-step charging schedules into physical safety evidence.
- The system connects AC-PF/OPF-labeled scenarios, temporal surrogate screening, and UQ/OOD policy gates to evaluate voltage and loading risk before approval.
- When a schedule is risky, the output is not only a rejection; it provides grid-side reasons, constraints, and a counter-offer pathway that the EV-side scheduler can adapt.
- The system turns EV charging intent into grid-side safety evidence.

**Visual direction:** Conclusion flow from EV schedule to evidence-bound verdict or counter-offer.

**Generated visual asset:** `assets/slide40_conclusion_flow.png`

![conclusion_flow](assets/slide40_conclusion_flow.png)

**Presenter notes:**

- End by returning to the system value: the project is an evidence pipeline from EV intent to grid-side decision support.

**Source references:**

- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

## Benchmark Models Table

Slide 32 uses the following measured benchmark values.

| Model | V MAE | Line MAE | Macro F1 | Violation recall | False-safe | Status |
|---|---:|---:|---:|---:|---:|---|
| Persistence | 0.0083 | 17.7488 | 0.2359 | 0.0000 | 1.0000 | measured |
| Time-index mean | 0.0076 | 16.4686 | 0.2359 | 0.0000 | 1.0000 | measured |
| Ridge sequence | 0.0063 | 13.3232 | 0.3506 | 0.2622 | 0.6975 | measured |
| HistGradientBoosting | 0.0063 | 13.2150 | 0.3222 | 0.1255 | 0.7503 | measured |
| GConvGRU / T-GCN | 0.0109 | 5.2507 | 0.4917 | 0.6598 | 0.3206 | measured |
| EdgeTemporalPFNet | 0.0099 | 6.2354 | 0.4979 | 0.6981 | 0.3012 | measured |

## Final Deck Structure

1. Title
2. Roadmap
3. Problem Definition
4. Aim & Objectives
5. Literature Review
6. Proposed System
7. Contributions & Uniqueness
8. Testing Procedures and Results
9. Cost Analysis and Timetable
10. Limitations, Future Work, and Conclusion

Cost Analysis and Timetable stay together as one agenda item.