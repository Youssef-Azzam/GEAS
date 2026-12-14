# Final Project Completion And Scenario Truth Matrix

Date: 2026-06-17

## Bottom Line

The project is now strong enough to demonstrate the full workflow, but it is not yet complete as a fully promoted production-grade advisory system. The dashboard, support API, advisory runtime, selected-station mapper, and golden demo route are working. The remaining completion gap is mainly model promotion, scenario truth cleaning, OPF overlay integration, and normalized station sessions.

## Project Layer Table

| Layer | Current state | Safe claim today | Not safe to claim yet | What is missing |
| --- | --- | --- | --- | --- |
| V3 physical dashboard bundle | Exists at `dashboard/public/data/final-twin-v3`; default source for `/final-twin`. | Use for topology, placement, scenario summaries, and support-backed solved PF demos. | Do not say every scenario has full local PF replay loaded. | Scenario truth/status column per scenario and support-payload coverage index. |
| PF support API | Exists via `scripts/serve_pf_surrogate_dashboard.py`; supports object detail, scenario loads, station trace, advisory context. | Can provide support-backed solved PF replay for selected chart-ready cases. | Do not treat missing support payload as zero load or complete data. | Hard scenario resolver/status endpoint: solved, summary-only, static-only, invalid. |
| Golden demo | Exists: `demo=chart-ready`, `demo=golden`, `demo=golden-ev`, `demo=golden-admin`. | Deterministic video/demo path with region `LPN-S006019`, scenario `boundary_safe_2`, station `137778`. | Do not say this station has real per-car session ledger. | Rebuild Docker after latest UI edits; optionally add in-app "Golden case" menu button. |
| Dashboard role shell | Implemented for Grid Operator, EV Operator, Admin. | Role-based shell, source chips, compact IDs, URL state, video mode. | Do not say Researcher/API Operator is fully implemented. | Component split cleanup and future Researcher role. |
| Station sessions | Final honest mode implemented. | Shows 48-step station/PCC or area EV scenario trace evidence. | Do not call it observed per-car sessions. | Generate `station_session_timeline.parquet` with proven station + scenario + time_index join. |
| Advisory runtime | Service endpoints exist; live selected-station evaluation works for golden case. | `/v1/proposals/evaluate` can return audit ID; fixtures are separate. | Do not call current mock/model adapter an operational approval. | Promote real model checkpoints into model registry and persist station-specific advisory results. |
| Snapshot bridge | Implemented via advisory snapshot bridge mapping. | Golden selected station/scenario can attach snapshot/sequence context. | Do not invent snapshot IDs for unmapped scenarios. | Make bridge coverage visible and sortable by scenario truth status. |
| EV-side RL | Offline/portable context exists; dashboard panel explains role boundary. | RL chooses station; DigitalTwin supplies grid advisory risk. | Do not say EV-side RL solves PF or predicts voltage directly. | Live EV-side recommendation API integration and validated station action mapping. |
| OPF/AC-OPF layer | Evidence/canary artifacts exist; dashboard overlay is not fully integrated. | OPF/AC-PF can remain the physics fallback/backup plan. | Do not say OPF overlays are complete for every dashboard scenario. | Validated OPF overlay manifest, API endpoint, UI layer, and repair-result contract. |
| Surrogate proof model | Local1000 model evidence exists: `circuit_gnn_h96_l4` reached 91.75% accuracy, 0.752 macro-F1, 0 false-safe in test. | Proves the GNN workflow and safety-oriented evaluation path. | Do not claim 98-99% non-leaky three-class production accuracy. | Boundary data and final promoted model. |
| Best-start model | Current best model is good enough as a starting screening/research candidate, not final production. | Can be used to show model workflow and candidate advisory acceleration. | Do not make it the sole authority when uncertainty or OOD occurs. | Calibration, UQ/OOD gates, false-safe audit, model registry promotion. |
| Ultimate advisory model | Not complete/promoted. | This is the target final layer. | Do not claim it exists until registry/runtime prove it. | Full V3 empirical-balanced training, final surrogate, UQ/OOD, counter-offer model, registry manifest. |

## Model Table

| Model | Exists? | Role | Current evidence | Runtime use today | Completion status |
| --- | --- | --- | --- | --- | --- |
| Proof-of-workflow GNN | Yes | Proves graph surrogate pipeline works. | `circuit_gnn_h96_l4`: 91.75% test accuracy, 0.752 macro-F1, 94.62% violation recall, 0 false-safe in test. | Good for thesis evidence and workflow proof. | Exists, but not final advisory authority. |
| Best-start advisory surrogate | Partial | Fast screening model candidate for advisory acceleration. | Strong enough to start development, but NEAR class and calibration need work. | Can be used behind UQ/OOD gates or as mock/model adapter. | Needs promotion and registry manifest. |
| Ultimate final surrogate | No | Final fast PF/OPF/advisory model. | Target: broader V3 empirical-balanced coverage, low false-safe, calibrated uncertainty. | Not runtime-authoritative yet. | Missing. |
| OPF/AC-PF fallback engine | Partial/available as evidence and workflow | Physics fallback when surrogate is unavailable, uncertain, OOD, or high risk. | Claim ledger supports OPF repair workflow with AC PF validation, but dashboard overlay is not fully wired. | Should remain backup plan even after surrogate promotion. | Needs service-level integration and visible fallback status. |
| EV-side RL policy | Partial/offline | Chooses station/recommendation action. | Offline EV-side context and replay package exist. | Dashboard explains role; not live-integrated. | Needs live API connection and validated action mapping. |

## Scenario Truth Categories

There is no single canonical `soft_pf` field exposed in the dashboard bundle. The safer taxonomy should be created explicitly.

| Category | Meaning | Can show map/topology? | Can show solved PF charts? | Can run live advisory? | Sort order |
| --- | --- | --- | --- | --- | --- |
| `solved_pf_support_backed` | Full scenario ID, `pf_converged=true`, valid labels, finite voltage/loading, support payload or chunks available. | Yes | Yes | Yes, if snapshot bridge exists. | 1 |
| `solved_pf_summary_only` | Scenario index has solved labels, but detailed support payload is missing locally. | Yes | Summary only, not full replay. | Maybe only after support payload or fallback solve. | 2 |
| `opf_proxy_control` | Scenario family indicates OPF proxy/control, but not full validated AC-OPF overlay. | Yes | Only source-labeled PF/proxy fields. | Yes only if proposal has solved snapshot context. | 3 |
| `static_topology_only` | Nodes/edges/assets exist but solved PF replay is missing. | Yes | No. | No, unless AC-PF/OPF fallback generates snapshot first. | 4 |
| `soft_or_proxy_pf` | Weak/derived/proxy PF-like data without full solved payload. This should be a label we create, not an assumption. | Yes | Only if clearly labeled as proxy/partial. | Not as final live advisory unless escalated to solver. | 5 |
| `unsolved_or_invalid_pf` | PF did not converge, labels invalid, hard QA fail, or missing finite physics outputs. | Maybe for topology only. | No. | No. Route to fallback solver or block. | 6 |

## Advisory Rule

The advisory service can exist for every scenario family, but a live station advisory should only run when the selected scenario has:

1. full `scenario_id`;
2. selected `station_id`;
3. support-backed station/PCC or area trace;
4. advisory `snapshot_id` / `sequence_id`;
5. valid proposal request shape;
6. model source label or fallback solver source label.

If any of those are missing, the service should either block honestly or escalate to the AC-PF/OPF fallback path. It should not silently use a static scenario as solved grid truth.

## Needed Scenario Cleaning Pass

| Task | Purpose | Output |
| --- | --- | --- |
| Add `scenario_truth_status` | Separate solved, summary-only, static, proxy, invalid. | CSV/JSON status table loaded by dashboard and support API. |
| Add `support_payload_available` | Prevent blank charts and false PF claims. | Boolean plus payload path/chunk count. |
| Add `advisory_context_available` | Tell whether live selected-station advisory can run. | Snapshot bridge coverage status. |
| Add `opf_overlay_available` | Keep OPF separate from PF/support data. | Overlay manifest and UI status. |
| Sort scenario selector by status | Solved first, unsolved/static later. | Better demo and operator UX. |
| Hide or group static-only scenarios | Avoid confusing marketing/demo flow. | Selector groups: Solved, Summary, Static/Unsolved. |

## Remaining Program Completion Checklist

| Priority | Missing item | Why it matters |
| --- | --- | --- |
| P0 | Scenario truth/status index | Prevents mixing solved PF, static topology, proxy, and invalid scenarios. |
| P0 | Promote real advisory model registry checkpoint | Replaces `Live API / mock model` with real model source when ready. |
| P0 | AC-PF/OPF fallback service path | Guarantees advisory can fall back to physics when model/payload fails. |
| P1 | OPF overlay integration | Makes repair/control layer visible in dashboard. |
| P1 | Final calibrated surrogate with UQ/OOD gates | Needed before fast advisory can be trusted without solver fallback. |
| P1 | Station session ledger export | Needed before claiming observed station sessions. |
| P2 | EV-side RL live recommendation API | Completes station-choice loop. |
| P2 | Scenario selector grouping and cleanup UI | Makes solved scenarios easy to pick and hides weak/static rows from normal demos. |

