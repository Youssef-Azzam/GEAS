from __future__ import annotations

from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "31_Scenario_Factory_V3_End_To_End_Digital_Twin_Pipeline.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = [
    md(
        r"""
# Scenario Factory V3 End-To-End Digital Twin Pipeline

This notebook is the main operator/developer interface for the Scenario Factory V3 digital-twin pipeline.

It runs the project from source evidence and configuration through:

1. source registry and provenance,
2. UKPN/LPN base-load calibration,
3. empirical EV session library,
4. capacity-aware PCC assignment,
5. upstream network evidence and transformer roll-up constraints,
6. EV-active Scenario Factory V3 canary scenarios,
7. PF/OPF-proxy contract labels,
8. QA gates and quarantine decisions,
9. training/dashboard readiness outputs.

Project truth:

- This is a representative UKPN/LPN synthetic LV digital twin.
- Do not claim hidden UKPN LV cable truth.
- Critical PF is not full time-slice PF.
- OPF proxy is not full AC OPF unless implemented as a true full AC OPF formulation.
- Full 6,700-area generation remains blocked until canary QA and physical PF integration pass.

Required context docs:

- `docs/obsidian/smart_grid_ev_load_integration_rebuild/00_Master_Plan.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/15_Developer_Implementation_Blueprint.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/16_Algorithm_Research_Notes.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/18_Research_Backed_Decision_Register.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/19_Agent_Execution_Order.md`
- `docs/obsidian/smart_grid_ev_load_integration_rebuild/13_QA_Gates_And_Acceptance.md`
"""
    ),
    md(
        r"""
## 1. Configuration

This cell defines the project paths, execution mode, and rebuild switches.

Default behavior is canary-safe and reproducible. It can rebuild all Agent 1-7 artifacts from the available local data, but it does **not** launch a full 6,700-area generation. `RUN_MODE="contract_5"` is the fast default; `integration_20` exports physical PF-worker scenario tables without solving; `physical_100` is the explicit real pandapower smoke path.

Set `RUN_TESTS = True` only when you want the notebook to run the V3 pytest suite at the end.
"""
    ),
    code(
        r"""
from pathlib import Path

from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRID_EV_ADVISORY_DATA = Path(os.environ.get("GEAS_LEGACY_DATA_ROOT", str(Path.cwd() / "data")))

DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
REPORT_ROOT = DATA_LAKE_ROOT / "v3" / "reports" / "scenario_factory_v3"
FULL_SOLVER_SCAN_ROOT = DATA_LAKE_ROOT

RUN_MODE = "contract_5"  # contract_5 | integration_20 | physical_100
PF_CAMPAIGN_MODE = "peak_critical"  # peak_critical | sampled6 | sampled12 | all48
SMOKE_AREA_COUNT = 100
INTEGRATION_AREA_COUNT = 20
V3_SMOKE_FAMILY_COUNT = 14
SCENARIO_FAMILY_MODE = "v3_current_14_family_smoke"
RUN_REAL_PANDAPOWER_PF = False  # Set True only for physical_100; this can run for hours.

if RUN_MODE == "contract_5":
    ACTIVE_AREA_COUNT = 5
    RUN_ID = "pf_surrogate_v3_canary"
elif RUN_MODE == "integration_20":
    ACTIVE_AREA_COUNT = INTEGRATION_AREA_COUNT
    RUN_ID = "pf_surrogate_v3_integration20"
elif RUN_MODE == "physical_100":
    ACTIVE_AREA_COUNT = SMOKE_AREA_COUNT
    RUN_ID = f"pf_surrogate_v3_physical_smoke{SMOKE_AREA_COUNT}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
else:
    raise ValueError(f"Unsupported RUN_MODE={RUN_MODE!r}")

SCENARIO_ROOT = DATA_LAKE_ROOT / "v3" / "scenario_factory" / f"snapshot={RUN_ID}"
TOPOLOGY_ROOT = DATA_LAKE_ROOT / "v3" / "topology" / "phase3_9" / f"snapshot={RUN_ID}"
SOLVER_ROOT = DATA_LAKE_ROOT / "v3" / "solver" / f"snapshot={RUN_ID}"

RUN_SOURCE_REGISTRY = True
RUN_BASE_LOAD_CALIBRATION = True
RUN_EV_SESSION_LIBRARY = True
RUN_PCC_ASSIGNMENT = True
RUN_UPSTREAM_NETWORK_EVIDENCE = True
RUN_SCENARIO_FACTORY = True
RUN_PF_OPF_CONTRACT = True
RUN_QA_GATES = True
RUN_TESTS = False

# EV library ingestion caps keep the notebook canary-safe while still using real ACN, Dundee, and Optimise Prime files.
# Set these to None only when you deliberately want full ingestion and have time/RAM for it.
MAX_ACN_SESSIONS_PER_FILE = 5000
MAX_DUNDEE_FILES = 12
MAX_DUNDEE_ROWS_PER_FILE = 5000
MAX_OPTIMISE_PRIME_FLEET_FILES = 12
MAX_OPTIMISE_PRIME_ROWS_PER_FILE = 5000
MAX_OPTIMISE_PRIME_PROFILE_ROWS = 5000

QA_ROOT_NAME_FILTER = RUN_ID if RUN_MODE != "contract_5" else "pf_surrogate_v3_canary"

for path in [REPORT_ROOT, SCENARIO_ROOT, TOPOLOGY_ROOT, SOLVER_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Data lake root:", DATA_LAKE_ROOT)
print("Report root:", REPORT_ROOT)
print("Scenario root:", SCENARIO_ROOT)
print("Topology root:", TOPOLOGY_ROOT)
print("Solver root:", SOLVER_ROOT)
print("Run mode:", RUN_MODE)
print("PF campaign mode:", PF_CAMPAIGN_MODE)
print("Active area count:", ACTIVE_AREA_COUNT)
print("Run real pandapower PF:", RUN_REAL_PANDAPOWER_PF)
"""
    ),
    md(
        r"""
## 2. Imports And Project Guardrails

This cell imports the V3 modules and checks the non-negotiable configuration rules. The most important guard is that global alpha remains disabled. V3 uses empirical session replay, discrete count-growth, and boundary search instead.
"""
    ),
    code(
        r"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from implementation_root.scenario_factory.v3 import (
    PhysicalSmokePaths,
    ScenarioFactoryV3Config,
    default_source_datasets,
    registry_frame,
    missing_required_sources,
    run_v3_physical_pf_smoke,
    write_physical_smoke_area_selection,
    write_physical_smoke_readiness,
    write_pf_surrogate_v3_canary_scenarios,
    write_pf_opf_solver_outputs_from_scenario_snapshot,
    write_qa_gate_outputs,
    write_smoke_topology_snapshot,
    write_v3_physical_scenario_snapshot,
    normalize_pf_campaign_mode,
    campaign_modes_dataframe,
)
from implementation_root.scenario_factory.v3.base_load_calibration import write_base_load_calibration_outputs
from implementation_root.scenario_factory.v3.ev_session_library import write_ev_session_library_outputs
from implementation_root.scenario_factory.v3.pcc_assignment import write_pcc_assignment_outputs
from implementation_root.scenario_factory.v3.reports import render_source_registry_report, write_report
from implementation_root.scenario_factory.v3.upstream_network import write_upstream_network_outputs

CONFIG = ScenarioFactoryV3Config(
    project_root=PROJECT_ROOT,
    grid_ev_advisory_data=GRID_EV_ADVISORY_DATA,
    pf_detail_mode=normalize_pf_campaign_mode(PF_CAMPAIGN_MODE).pf_detail_mode,
    enable_global_alpha=False,
    canary_area_min=1,
    canary_area_max=max(100, ACTIVE_AREA_COUNT),
)
CONFIG.validate()

def format_duration(seconds):
    seconds = max(float(seconds), 0.0)
    if seconds < 1:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minute:02d}m {sec:02d}s"
    if minute:
        return f"{minute}m {sec:02d}s"
    return f"{sec}s"

def print_stage_runtime(stage_name, start, completed_items=None, unit="item"):
    elapsed = time.perf_counter() - start
    if completed_items:
        avg = elapsed / max(int(completed_items), 1)
        print(f"{stage_name} runtime: {format_duration(elapsed)}; average {format_duration(avg)}/{unit}")
    else:
        print(f"{stage_name} runtime: {format_duration(elapsed)}")

print("ScenarioFactoryV3Config validated.")
print("Global alpha enabled:", CONFIG.enable_global_alpha)
display(campaign_modes_dataframe())
"""
    ),
    md(
        r"""
## 3. Agent 01 - Source Registry And Provenance

References:

- `01_Source_Data_Inventory.md`
- `18_Research_Backed_Decision_Register.md`

This stage inventories every local dataset the V3 pipeline is allowed to use. A later scenario must not claim to use data that is not represented in this registry. Missing required sources are written explicitly rather than silently invented.
"""
    ),
    code(
        r"""
if RUN_SOURCE_REGISTRY:
    sources = default_source_datasets(project_root=PROJECT_ROOT, grid_ev_data=GRID_EV_ADVISORY_DATA)
    source_registry = registry_frame(sources)
    missing_sources = missing_required_sources(sources)

    source_registry.to_csv(REPORT_ROOT / "source_registry.csv", index=False)
    write_report(REPORT_ROOT / "source_registry.md", render_source_registry_report(source_registry))
    (REPORT_ROOT / "source_dataset_manifest.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_count": int(len(source_registry)),
                "missing_required_count": int(len(missing_sources)),
                "sources": source_registry.to_dict(orient="records"),
                "caveat": "Representative UKPN/LPN synthetic LV digital twin; do not claim hidden UKPN LV cable truth.",
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
else:
    source_registry = pd.read_csv(REPORT_ROOT / "source_registry.csv")
    missing_sources = source_registry[(source_registry["required_for_v3"]) & (~source_registry["exists"])]

print("Source rows:", len(source_registry))
print("Missing required:", len(missing_sources))
display(source_registry[["dataset_id", "role", "exists", "required_for_v3", "authority_level"]])
"""
    ),
    md(
        r"""
## 4. Agent 02 - Base-Load Calibration

References:

- `06_Base_Load_Calibration_Spec.md`
- `04_UKPN_ESQCR_Standards_Metrics.md`

This stage builds an area-level base demand table. It separates measured, UKPN utilisation-calibrated, and profile-proxy areas so the dashboard and training reports do not falsely describe profile-only demand as measured demand.
"""
    ),
    code(
        r"""
if RUN_BASE_LOAD_CALIBRATION:
    base_loads = write_base_load_calibration_outputs(report_dir=REPORT_ROOT)
else:
    base_loads = pd.read_parquet(REPORT_ROOT / "base_load_calibration.parquet")

print("Base-load rows:", len(base_loads))
display(base_loads["base_load_quality"].value_counts(dropna=False).rename_axis("base_load_quality").reset_index(name="count"))
display(base_loads.head(5))
"""
    ),
    md(
        r"""
## 5. Agent 03 - EV Session Library

References:

- `07_EV_Session_Model_Spec.md`
- `08_Scenario_Factory_V3_Spec.md`

This stage normalizes ACN, Dundee, and Optimise Prime evidence into one EV session library. Every session keeps source, site type, arrival step, duration, energy, peak kW, charger rating, power factor, source path, and quality.
"""
    ),
    code(
        r"""
if RUN_EV_SESSION_LIBRARY:
    ev_sessions = write_ev_session_library_outputs(
        acn_root=GRID_EV_ADVISORY_DATA / "4- ACN-Data-Static-main",
        dundee_root=GRID_EV_ADVISORY_DATA / "5-Dundee",
        optimise_prime_root=GRID_EV_ADVISORY_DATA / "1- OptimizePrime",
        report_dir=REPORT_ROOT,
        max_acn_sessions_per_file=MAX_ACN_SESSIONS_PER_FILE,
        max_dundee_files=MAX_DUNDEE_FILES,
        max_dundee_rows_per_file=MAX_DUNDEE_ROWS_PER_FILE,
        max_optimise_prime_fleet_files=MAX_OPTIMISE_PRIME_FLEET_FILES,
        max_optimise_prime_rows_per_file=MAX_OPTIMISE_PRIME_ROWS_PER_FILE,
        max_optimise_prime_profile_rows=MAX_OPTIMISE_PRIME_PROFILE_ROWS,
    )
else:
    ev_sessions = pd.read_parquet(REPORT_ROOT / "ev_session_library.parquet")

print("EV session rows:", len(ev_sessions))
display(ev_sessions["source_dataset"].value_counts(dropna=False).rename_axis("source_dataset").reset_index(name="count"))
display(ev_sessions.head(5))
"""
    ),
    md(
        r"""
## 6. Agent 04 - Capacity-Aware PCC Assignment

References:

- `05_Topology_Rebuild_Spec.md`
- `07_EV_Session_Model_Spec.md`

This stage assigns EV station demand to plausible PCCs. It rejects MW-scale station loads unless the station is classified and supported as a depot/rapid-hub style connection, and it prevents large public EV loads from being placed on weak service laterals.
"""
    ),
    code(
        r"""
if RUN_PCC_ASSIGNMENT:
    pcc_assignments = write_pcc_assignment_outputs(
        report_dir=REPORT_ROOT,
        base_load_calibration_path=REPORT_ROOT / "base_load_calibration.parquet",
    )
else:
    pcc_assignments = pd.read_parquet(REPORT_ROOT / "pcc_assignment.parquet")

print("PCC assignment rows:", len(pcc_assignments))
display(pcc_assignments["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="count"))
display(pcc_assignments.head(5))
"""
    ),
    md(
        r"""
## 7. Phase 4B - Upstream Network Evidence And Roll-Up Constraints

References:

- `05_Topology_Rebuild_Spec.md`
- `15_Developer_Implementation_Blueprint.md`

This stage applies the upstream-network rule: observed UKPN overhead/above-ground line datasets are real route evidence where present, while hidden underground LV/service routes remain representative unless explicit shared cable truth exists.

It writes secondary transformer/base-load constraints and marks primary/upstream relationships as direct, proxy, or unmapped. The physical pandapower builder should consume these tables before injecting V3 base load and EV sessions.
"""
    ),
    code(
        r"""
if RUN_UPSTREAM_NETWORK_EVIDENCE:
    upstream_outputs = write_upstream_network_outputs(report_root=REPORT_ROOT)
else:
    upstream_outputs = {
        "overhead_route_inventory": REPORT_ROOT / "overhead_route_inventory.parquet",
        "upstream_network_evidence": REPORT_ROOT / "upstream_network_evidence.parquet",
        "secondary_primary_rollup_constraints": REPORT_ROOT / "secondary_primary_rollup_constraints.parquet",
        "upstream_network_evidence_report": REPORT_ROOT / "upstream_network_evidence_report.md",
    }

overhead_routes = pd.read_parquet(upstream_outputs["overhead_route_inventory"])
upstream_evidence = pd.read_parquet(upstream_outputs["upstream_network_evidence"])
rollup_constraints = pd.read_parquet(upstream_outputs["secondary_primary_rollup_constraints"])

print("Observed overhead route rows:", int(pd.to_numeric(overhead_routes["observed_route_row_count"], errors="coerce").fillna(0).sum()))
print("Upstream evidence rows:", len(upstream_evidence))
print("Roll-up constraint rows:", len(rollup_constraints))
display(overhead_routes[["dataset_id", "voltage_level", "observed_route_row_count", "bridge_evidence_level"]])
display(rollup_constraints["constraint_status"].value_counts(dropna=False).rename_axis("constraint_status").reset_index(name="count"))
"""
    ),
    md(
        r"""
## 8. Physical Smoke Area Selection And Topology Merge

This stage is only active for `integration_20` and `physical_100`.

It chooses areas that are safe for a physical secondary-area LV smoke test: base-load calibration exists, assigned PCC exists, transformer rating exists, the secondary transformer constraint is available, and the area has a topology root with the files required by the pandapower PF worker.

The merged topology root is a convenience snapshot for the smoke run. It does not create hidden UKPN underground LV cable truth.
"""
    ),
    code(
        r"""
selected_smoke_areas = pd.DataFrame()
smoke_rejections = pd.DataFrame()

if RUN_MODE in {"integration_20", "physical_100"}:
    selection_outputs = write_physical_smoke_area_selection(
        report_root=REPORT_ROOT,
        topology_search_root=DATA_LAKE_ROOT,
        area_count=ACTIVE_AREA_COUNT,
    )
    selected_smoke_areas = pd.read_parquet(selection_outputs["physical_smoke_area_selection"])
    smoke_rejections = pd.read_parquet(selection_outputs["physical_smoke_rejections"])
    topology_outputs = write_smoke_topology_snapshot(selected_smoke_areas, TOPOLOGY_ROOT)
    print("Selected smoke areas:", len(selected_smoke_areas))
    print("Smoke topology root:", TOPOLOGY_ROOT)
    print("Smoke topology files:", topology_outputs)
    display(selected_smoke_areas[["secondary_area_id", "assigned_pcc_count", "constraint_status", "topology_root_name"]].head(20))
else:
    print("RUN_MODE is contract_5; physical smoke area selection is skipped.")
"""
    ),
    md(
        r"""
## 9. Agent 05 - Scenario Factory V3 Scenarios

References:

- `08_Scenario_Factory_V3_Spec.md`
- `13_QA_Gates_And_Acceptance.md`

This stage creates EV-active V3 scenarios using the already-built source registry, base-load calibration, EV sessions, and PCC assignments. The canary includes empirical replay, stratified sampling, Sobol/LHS design, count-growth, boundary search, rare-event metadata, active-learning hook, and scenario-reduction metadata.
"""
    ),
    code(
        r"""
if RUN_SCENARIO_FACTORY:
    scenario_stage_start = time.perf_counter()
    if RUN_MODE in {"integration_20", "physical_100"}:
        if selected_smoke_areas.empty:
            raise RuntimeError("Physical smoke mode requires selected smoke areas before scenario export.")
        scenario_outputs = write_v3_physical_scenario_snapshot(
            selected_areas=selected_smoke_areas,
            scenario_root=SCENARIO_ROOT,
            report_root=REPORT_ROOT,
            config=CONFIG,
        )
    else:
        scenario_outputs = write_pf_surrogate_v3_canary_scenarios(
            report_root=REPORT_ROOT,
            output_root=SCENARIO_ROOT,
            config=CONFIG,
            area_count=ACTIVE_AREA_COUNT,
        )
    print_stage_runtime("Scenario Factory V3 export", scenario_stage_start, ACTIVE_AREA_COUNT, unit="area")
else:
    scenario_outputs = {
        "scenarios": SCENARIO_ROOT / "scenarios.parquet",
        "scenario_manifest": SCENARIO_ROOT / "scenario_manifest.json",
    }

scenarios = pd.read_parquet(scenario_outputs["scenarios"])
scenario_manifest = json.loads((SCENARIO_ROOT / "scenario_manifest.json").read_text(encoding="utf-8"))

print("Scenario rows:", len(scenarios))
print("Areas:", scenarios["secondary_area_id"].nunique())
print("EV-active:", int(scenarios["ev_activity_present"].sum()))
print("Global alpha used:", bool(scenarios["global_alpha_used"].any()))
if RUN_MODE in {"integration_20", "physical_100"}:
    print("PF-worker scenario manifest exists:", (SCENARIO_ROOT / "scenario_manifest.parquet").exists())
    print("PF-worker injection timeseries exists:", (SCENARIO_ROOT / "injection_timeseries.parquet").exists())
display(scenarios[["scenario_family", "scenario_group", "target_tier", "session_count", "total_ev_energy_kwh", "total_ev_peak_kw"]].head(20))
"""
    ),
    md(
        r"""
## 10. Agent 06 - PF/OPF Labels From Scenario Snapshot

References:

- `09_AC_PF_OPF_Labeling_Spec.md`
- `13_QA_Gates_And_Acceptance.md`

This stage consumes the Agent 05 scenario snapshot and writes the label files expected by the training and dashboard layers.

In `contract_5` mode it uses the deterministic PF/OPF contract evaluator. In `integration_20` mode it deliberately stops after the physical scenario export. In `physical_100` mode it can call the existing pandapower PF worker when `RUN_REAL_PANDAPOWER_PF=True`; this can take hours.
"""
    ),
    code(
        r"""
def _maybe_read_parquet(path):
    path = Path(path)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


if RUN_PF_OPF_CONTRACT:
    pf_stage_start = time.perf_counter()
    if RUN_MODE == "physical_100" and RUN_REAL_PANDAPOWER_PF:
        pf_campaign = normalize_pf_campaign_mode(PF_CAMPAIGN_MODE)
        solver_outputs = run_v3_physical_pf_smoke(
            topology_root=TOPOLOGY_ROOT,
            scenario_root=SCENARIO_ROOT,
            solver_root=SOLVER_ROOT,
            pf_mode=pf_campaign.pf_mode,
            pf_detail_mode=pf_campaign.pf_detail_mode,
            worker_id="local_v3_physical_smoke100",
            shard_id=RUN_ID,
        )
    elif RUN_MODE in {"integration_20", "physical_100"}:
        solver_outputs = {
            "labels": SOLVER_ROOT / "labels.parquet",
            "pf_node_labels": SOLVER_ROOT / "pf_node_labels.parquet",
            "pf_edge_labels": SOLVER_ROOT / "pf_edge_labels.parquet",
            "opf_proxy_labels": SOLVER_ROOT / "opf_proxy_labels.parquet",
            "run_manifest": SOLVER_ROOT / "run_manifest.json",
        }
        print("Physical scenario export complete; real pandapower PF skipped for this run mode/settings.")
    else:
        solver_outputs = write_pf_opf_solver_outputs_from_scenario_snapshot(
            scenario_root=SCENARIO_ROOT,
            solver_root=SOLVER_ROOT,
        )
    print_stage_runtime("PF/OPF label stage", pf_stage_start, len(scenarios) if "scenarios" in globals() else None, unit="scenario")
else:
    solver_outputs = {
        "labels": SOLVER_ROOT / "labels.parquet",
        "pf_node_labels": SOLVER_ROOT / "pf_node_labels.parquet",
        "pf_edge_labels": SOLVER_ROOT / "pf_edge_labels.parquet",
        "opf_proxy_labels": SOLVER_ROOT / "opf_proxy_labels.parquet",
        "run_manifest": SOLVER_ROOT / "run_manifest.json",
    }

labels = _maybe_read_parquet(solver_outputs["labels"])
node_labels = _maybe_read_parquet(solver_outputs["pf_node_labels"])
edge_labels = _maybe_read_parquet(solver_outputs["pf_edge_labels"])
opf_labels = _maybe_read_parquet(solver_outputs["opf_proxy_labels"])
run_manifest_path = SOLVER_ROOT / "run_manifest.json"
run_manifest = (
    json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest_path.exists()
    else {
        "critical_pf_not_full_timeslice": True,
        "opf_proxy_is_not_full_ac_opf": True,
        "run_real_pandapower_pf": False,
        "note": "No solver labels were produced in this dry-run mode.",
    }
)

print("PF labels:", len(labels))
print("Node labels:", len(node_labels))
print("Edge labels:", len(edge_labels))
print("OPF proxy rows:", len(opf_labels))
if labels.empty:
    print("Scenario source: <no labels in this mode>")
else:
    if "scenario_source" in labels.columns:
        print("Scenario source:", labels["scenario_source"].value_counts(dropna=False).to_dict())
    display(labels["primary_class"].value_counts(dropna=False).rename_axis("primary_class").reset_index(name="count"))
"""
    ),
    md(
        r"""
## 10. Agent 07 - QA Gates And Quarantine Decisions

References:

- `02_Current_Data_Audit.md`
- `04_UKPN_ESQCR_Standards_Metrics.md`
- `13_QA_Gates_And_Acceptance.md`

This stage audits solver labels and writes row-level decisions:

- `retain`
- `retain_with_warning`
- `quarantine`

Hard failures are excluded from default training/dashboard views. Soft warnings remain available but must carry visible reasons.
"""
    ),
    code(
        r"""
if RUN_QA_GATES:
    qa_outputs = write_qa_gate_outputs(
        solver_root=FULL_SOLVER_SCAN_ROOT,
        report_root=REPORT_ROOT,
        root_name_filter=QA_ROOT_NAME_FILTER,
    )
else:
    qa_outputs = {
        "qa_gate_rows": REPORT_ROOT / "qa_gate_rows.parquet",
        "qa_gate_report": REPORT_ROOT / "qa_gate_report.md",
    }

qa_rows = pd.read_parquet(qa_outputs["qa_gate_rows"])
print("QA rows:", len(qa_rows))
print("Audited roots:", qa_rows["snapshot_root"].nunique() if "snapshot_root" in qa_rows else 0)
if qa_rows.empty:
    print("Severity range: n/a")
    display(pd.DataFrame(columns=["qa_action", "count"]))
else:
    print("Severity range:", float(qa_rows["operator_severity_0_100"].min()), float(qa_rows["operator_severity_0_100"].max()))
    display(qa_rows["qa_action"].value_counts(dropna=False).rename_axis("qa_action").reset_index(name="count"))

v3_qa = qa_rows[qa_rows["snapshot_root"].eq(SOLVER_ROOT.name)].copy() if "snapshot_root" in qa_rows else pd.DataFrame()
print("V3 canary QA rows:", len(v3_qa))
if v3_qa.empty:
    display(pd.DataFrame(columns=["qa_action", "count"]))
else:
    display(v3_qa["qa_action"].value_counts(dropna=False).rename_axis("qa_action").reset_index(name="count"))
"""
    ),
    md(
        r"""
## 11. Readiness Assertions

This cell turns the pipeline into a gate. It fails loudly if the core V3 canary is not coherent enough for dashboard/training development.

The assertions are intentionally stricter for the V3 canary than for the old solver roots. Old v2 roots may have quarantined rows; that is exactly why Agent 07 exists.
"""
    ),
    code(
        r"""
assert len(missing_sources) == 0, "Required source paths are missing. Review source_registry.md."
assert len(base_loads) > 0, "Base-load calibration produced no rows."
assert len(ev_sessions) > 0, "EV session library produced no rows."
assert (pd.to_numeric(ev_sessions["energy_kwh"], errors="coerce").fillna(0) >= 0).all(), "Negative EV energy found."
assert len(pcc_assignments) > 0, "PCC assignment produced no rows."
assert (pcc_assignments["status"].astype(str).str.lower() == "assigned").any(), "No assigned PCCs exist."
assert len(overhead_routes) > 0, "Overhead route inventory produced no rows."
assert pd.to_numeric(overhead_routes["observed_route_row_count"], errors="coerce").fillna(0).sum() > 0, "No observed overhead routes found."
assert not overhead_routes["usable_for_hidden_underground_lv_truth"].any(), "Overhead route data was incorrectly treated as hidden underground LV truth."
assert len(upstream_evidence) == len(base_loads), "Upstream evidence should align to base-load area rows."
assert len(rollup_constraints) == len(base_loads), "Roll-up constraints should align to base-load area rows."
assert len(scenarios) > 0, "Scenario Factory V3 produced no scenarios."
assert scenarios["ev_activity_present"].all(), "Not every V3 scenario has EV activity."
assert not scenarios["global_alpha_used"].any(), "Global alpha was used; this is forbidden."

if RUN_MODE in {"integration_20", "physical_100"}:
    physical_manifest = SCENARIO_ROOT / "scenario_manifest.parquet"
    physical_injections = SCENARIO_ROOT / "injection_timeseries.parquet"
    assert physical_manifest.exists(), "Physical scenario_manifest.parquet was not exported."
    assert physical_injections.exists(), "Physical injection_timeseries.parquet was not exported."
    pf_manifest_rows = len(pd.read_parquet(physical_manifest))
    injection_rows = len(pd.read_parquet(physical_injections))
    assert pf_manifest_rows == len(scenarios), "PF-worker manifest must align one-to-one with V3 scenarios."
    assert injection_rows > 0, "Physical injection_timeseries.parquet is empty."

if RUN_MODE == "contract_5":
    assert len(labels) == len(scenarios), "Agent 06 labels must align one-to-one with Agent 05 scenarios in contract mode."
    assert set(labels["scenario_source"]) == {"agent05_scenario_snapshot"}, "Agent 06 did not consume Agent 05 scenarios."
    assert labels["operator_severity_0_100"].between(0, 100).all(), "Operator severity escaped 0-100 bounds."
    assert opf_labels["opf_proxy_is_not_full_ac_opf"].all(), "OPF proxy caveat missing."
    assert v3_qa["qa_action"].ne("quarantine").all(), "V3 canary contains quarantined rows."
elif RUN_MODE == "physical_100" and RUN_REAL_PANDAPOWER_PF:
    assert len(labels) == len(scenarios), "Physical PF labels must align one-to-one with V3 scenarios."
    assert len(node_labels) > 0, "Physical PF node labels are missing."
    assert len(edge_labels) > 0, "Physical PF edge labels are missing."
    assert labels["operator_severity_0_100"].between(0, 100).all() if "operator_severity_0_100" in labels else True
elif RUN_MODE in {"integration_20", "physical_100"}:
    assert labels.empty, "Dry-run physical modes should not silently create solver labels."

assert run_manifest["critical_pf_not_full_timeslice"] is True, "Critical PF caveat missing."

print("V3 pipeline readiness assertions passed.")
"""
    ),
    md(
        r"""
## 12. Training And Dashboard Handoff

This cell writes a compact readiness handoff for Notebook 30 and the dashboard/API work.

Training policy:

- use only rows that pass QA or are explicitly retained with warning under a documented policy;
- exclude `qa_action == quarantine`;
- keep area-held-out splits;
- do not feed leakage fields into model tensors;
- keep v2 critical data and V3 canary data versioned separately.
"""
    ),
    code(
        r"""
physical_readiness = {}
if RUN_MODE in {"integration_20", "physical_100"}:
    physical_paths = PhysicalSmokePaths(
        scenario_root=SCENARIO_ROOT,
        topology_root=TOPOLOGY_ROOT,
        solver_root=SOLVER_ROOT,
        report_root=REPORT_ROOT,
    )
    physical_readiness_outputs = write_physical_smoke_readiness(
        paths=physical_paths,
        area_count=ACTIVE_AREA_COUNT,
        scenario_count_expected=ACTIVE_AREA_COUNT * V3_SMOKE_FAMILY_COUNT,
        run_real_pf=RUN_REAL_PANDAPOWER_PF,
        qa_root_name_filter=QA_ROOT_NAME_FILTER,
    )
    physical_readiness = json.loads(
        physical_readiness_outputs["physical_smoke_readiness_json"].read_text(encoding="utf-8")
    )

readiness = {
    "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "run_mode": RUN_MODE,
    "project_root": str(PROJECT_ROOT),
    "report_root": str(REPORT_ROOT),
    "scenario_root": str(SCENARIO_ROOT),
    "solver_root": str(SOLVER_ROOT),
    "source_count": int(len(source_registry)),
    "missing_required_source_count": int(len(missing_sources)),
    "base_load_rows": int(len(base_loads)),
    "ev_session_rows": int(len(ev_sessions)),
    "pcc_assignment_rows": int(len(pcc_assignments)),
    "observed_overhead_route_rows": int(pd.to_numeric(overhead_routes["observed_route_row_count"], errors="coerce").fillna(0).sum()),
    "upstream_network_evidence_rows": int(len(upstream_evidence)),
    "rollup_constraint_counts": {str(k): int(v) for k, v in rollup_constraints["constraint_status"].value_counts(dropna=False).to_dict().items()},
    "v3_scenario_rows": int(len(scenarios)),
    "v3_area_count": int(scenarios["secondary_area_id"].nunique()),
    "v3_ev_active_rows": int(scenarios["ev_activity_present"].sum()),
    "v3_pf_label_rows": int(len(labels)),
    "v3_node_label_rows": int(len(node_labels)),
    "v3_edge_label_rows": int(len(edge_labels)),
    "v3_opf_proxy_rows": int(len(opf_labels)),
    "qa_rows": int(len(qa_rows)),
    "qa_action_counts": {str(k): int(v) for k, v in qa_rows["qa_action"].value_counts(dropna=False).to_dict().items()},
    "v3_qa_action_counts": {str(k): int(v) for k, v in v3_qa["qa_action"].value_counts(dropna=False).to_dict().items()},
    "physical_smoke_decision": physical_readiness.get("decision"),
    "physical_smoke_blockers": physical_readiness.get("blockers", []),
    "physical_runtime_estimates": physical_readiness.get("runtime_estimates", {}),
    "can_train_contract_models": bool((not v3_qa.empty) and v3_qa["qa_action"].ne("quarantine").all()),
    "can_claim_full_time_slice_pf": False,
    "can_claim_full_ac_opf": False,
    "caveat": "Representative UKPN/LPN synthetic LV digital twin; do not claim hidden UKPN LV cable truth.",
}

(REPORT_ROOT / "digital_twin_v3_pipeline_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")

readiness_md = [
    "# Digital Twin V3 Pipeline Readiness",
    "",
    f"- Created UTC: {readiness['created_at_utc']}",
    f"- Run mode: `{RUN_MODE}`",
    f"- V3 scenario rows: {readiness['v3_scenario_rows']}",
    f"- V3 PF label rows: {readiness['v3_pf_label_rows']}",
    f"- V3 OPF proxy rows: {readiness['v3_opf_proxy_rows']}",
    f"- V3 QA actions: {readiness['v3_qa_action_counts']}",
    f"- Physical smoke decision: {readiness['physical_smoke_decision'] or '<not applicable>'}",
    f"- Physical runtime estimates: {readiness['physical_runtime_estimates'] or '<available after real PF run>'}",
    f"- Full time-slice PF claim allowed: {readiness['can_claim_full_time_slice_pf']}",
    f"- Full AC OPF claim allowed: {readiness['can_claim_full_ac_opf']}",
    "",
    "Do not claim hidden UKPN LV cable truth.",
]
(REPORT_ROOT / "digital_twin_v3_pipeline_readiness.md").write_text("\n".join(readiness_md), encoding="utf-8")

display(pd.DataFrame([readiness]).T.rename(columns={0: "value"}))
"""
    ),
    md(
        r"""
## 13. Optional Test Sweep

This cell runs the V3 pytest suite when `RUN_TESTS = True`. It is optional because notebook users often want fast orchestration first and full tests second.
"""
    ),
    code(
        r"""
if RUN_TESTS:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_scenario_factory_v3_contracts.py",
        "tests/test_scenario_factory_v3_base_load_calibration.py",
        "tests/test_scenario_factory_v3_ev_session_library.py",
        "tests/test_scenario_factory_v3_pcc_assignment.py",
        "tests/test_scenario_factory_v3_scenario_builder.py",
        "tests/test_scenario_factory_v3_pf_opf_canary.py",
        "tests/test_scenario_factory_v3_qa_gates.py",
        "tests/test_scenario_factory_v3_physical_smoke.py",
        "-q",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=PROJECT_ROOT)
else:
    print("RUN_TESTS is False; skipping pytest sweep.")
"""
    ),
    md(
        r"""
## 13. End State

After a successful run, the V3 canary digital-twin contract is ready for dashboard integration and training-pipeline development.

What is ready:

- source registry,
- base-load calibration,
- EV session library,
- PCC assignment,
- V3 scenario canary,
- PF/OPF contract labels,
- QA gate quarantine rows,
- readiness report.

What is still not a final thesis claim:

- full daily time-slice PF,
- full AC OPF,
- hidden UKPN LV cable truth,
- full 6,700-area production generation.

The next production milestone is replacing the deterministic contract evaluator with real pandapower network construction and staged physical PF validation.
"""
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
