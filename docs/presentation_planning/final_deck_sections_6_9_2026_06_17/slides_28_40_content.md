# Final Presentation Slides 28-40 Content Package

Generated: 2026-06-17

This file contains the exact slide content for sections 6-9 of the final project deck. It is intended to be used as the source document for building the final presentation or PDF.

## Agenda Mapping

| Deck section | Slides | Topic |
|---|---:|---|
| 6 | 28-29 | Contributions & Uniqueness |
| 7 | 30-33 | Testing Procedures and Results |
| 8 | 34-36 | Cost Analysis and Timetable |
| 9 | 37-40 | Limitations, Future Work, and Conclusion |

## Slide-by-Slide Content

### Slide 28 - Contributions & Uniqueness

- Type: `divider`
- Section number: `6`
- Asset: `assets/slide28_divider_contributions.png`

On-slide content:
- Section divider

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 29 - Contributions & Uniqueness

- Type: `content`
- Asset: `assets/slide29_contributions_uniqueness.png`

On-slide content:
- Physics-labeled schedule assessment
- 48-step temporal surrogate screening
- UQ/OOD safety gates
- OPF-aware counter-offer pathway
- API + dashboard audit trail

Speaker intent:
- The contribution is not a single model. It is the integrated chain from schedule proposal to physics labels, surrogate prediction, safety gates, counter-offer constraints, and auditable operator evidence.
- The system is grid-side advisory infrastructure. It gives an EV-side optimizer constraints and evidence instead of directly dispatching chargers.

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 30 - Testing Procedures and Results

- Type: `divider`
- Section number: `7`
- Asset: `assets/slide30_divider_testing.png`

On-slide content:
- Section divider

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 31 - Testing Procedure

- Type: `process`
- Asset: `assets/slide31_testing_procedure_flow.png`

On-slide content:
- Input scenarios
- AC-PF / OPF truth labels
- Train / validation / area-held-out test
- Model prediction
- Safety gate evaluation
- Post-repair AC-PF validation

Speaker intent:
- The test procedure follows the same safety chain as the intended runtime system.
- Area-held-out testing is important because the model must generalize across feeders and not memorize one secondary area.

Source references:
- `docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 32 - Benchmark Results

- Type: `table`
- Asset: `assets/slide32_benchmark_results_table.png`

On-slide content:
- Use the benchmark table with false-safe rate as a first-class safety metric.
- Best measured false-safe among the shown temporal models: EdgeTemporalPFNet = 0.3012.
- Best measured line-loading MAE among the shown temporal models: GConvGRU / T-GCN = 5.2507.
- Persistence and time-index baselines have false-safe rate 1.0000 and are not acceptable as approval models.

Speaker intent:
- Lower false-safe rate is better because a false-safe output means the model says the schedule is safe when the physical class is not safe.
- The temporal GNNs improve the safety metrics substantially over naive baselines, but the raw model is still not enough for autonomous approval.

Source references:
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`

### Slide 33 - Safety Testing

- Type: `matrix`
- Asset: `assets/slide33_safety_testing_matrix.png`

On-slide content:
- Voltage prediction
- Line loading prediction
- Violation recall
- False-safe rate
- Area-held-out generalisation
- UQ/OOD rejection behaviour

Speaker intent:
- Safety testing is broader than regression error. A model can have good average error and still be unsafe if it misses violations.
- UQ and OOD gates are kept in the testing story because final approval must be conservative under unfamiliar schedules or feeders.

Source references:
- `docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/uq_calibration.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/ood_groups.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex`

### Slide 34 - Cost Analysis and Timetable

- Type: `divider`
- Section number: `8`
- Asset: `assets/slide34_divider_cost_timetable.png`

On-slide content:
- Section divider

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 35 - Cost Analysis

- Type: `comparison`
- Asset: `assets/slide35_cost_analysis.png`

On-slide content:
- Prototype cost: open-source tools, local development, research-grade dashboard/API, and development/validation time.
- Deployment cost: cloud/server hosting, cybersecurity, utility data integration, monitoring, and maintenance.
- Main practical cost driver in the prototype is engineering time, data management, and validation rather than software licensing.

Speaker intent:
- The prototype deliberately uses an open-source research stack: Python, pandapower, CVXPY, PyTorch, FastAPI, and dashboard tooling.
- A utility deployment would move cost into integration, security, monitoring, data access, and operational certification.

Source references:
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md`
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 36 - Timetable

- Type: `gantt`
- Asset: `assets/slide36_timetable_gantt.png`

On-slide content:
- Literature + scope
- Dataset + AC-PF labels
- OPF repair labels
- Surrogate modelling
- UQ/OOD gates
- API + dashboard
- Testing + thesis writing

Speaker intent:
- The timetable should be shown as overlapping workstreams because labeling, training, API development, dashboard work, and thesis writing were not strictly serial.
- OPF labeling and final model training can run while API/dashboard/thesis work continues.

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/39_Phase2_To_Finish_Grid_EV_Advisory_Project_Plan.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 37 - Limitations, Future Work, and Conclusion

- Type: `divider`
- Section number: `9`
- Asset: `assets/slide37_divider_limitations.png`

On-slide content:
- Section divider

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 38 - Limitations and Challenges

- Type: `matrix`
- Asset: `assets/slide38_limitations_matrix.png`

On-slide content:
- Representative feeders, not full utility deployment
- Surrogate validity limited by training distribution
- OOD schedules require rejection or caution
- Counter-offers are advisory, not charger dispatch
- Prototype not utility-certified

Speaker intent:
- The limitations should be presented as controlled engineering boundaries, not weaknesses hidden from the examiner.
- The system is designed to reject or escalate outside-support cases instead of returning a confident unsafe approval.

Source references:
- `docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex`
- `docs/latex/grid_ev_advisory_final_technical_report/tables/ood_groups.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`

### Slide 39 - Future Work

- Type: `roadmap`
- Asset: `assets/slide39_future_work_roadmap.png`

On-slide content:
- More real feeder data
- Larger-scale deployment testing
- Real-time smart meter integration
- Stronger cyber/security layer
- Full EV-side closed-loop integration

Speaker intent:
- Future work extends the same architecture rather than replacing it: more data, stronger deployment validation, live telemetry, stronger security, and deeper EV-side integration.

Source references:
- `docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/43_EV_Side_MaskablePPO_Grid_API_Integration_Plan.md`
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

### Slide 40 - Conclusion

- Type: `summary`
- Asset: `assets/slide40_conclusion_flow.png`

On-slide content:
- This project built a grid-side EV advisory digital twin that translates proposed 48-step charging schedules into physical safety evidence.
- The system connects AC-PF/OPF-labeled scenarios, temporal surrogate screening, and UQ/OOD policy gates to evaluate voltage and loading risk before approval.
- When a schedule is risky, the output is not only a rejection; it provides grid-side reasons, constraints, and a counter-offer pathway that the EV-side scheduler can adapt.
- The system turns EV charging intent into grid-side safety evidence.

Speaker intent:
- End by returning to the system value: the project is an evidence pipeline from EV intent to grid-side decision support.

Source references:
- `docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md`

## Benchmark Table Used For Slide 32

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

Cost Analysis and Timetable are intentionally kept together as one agenda item.