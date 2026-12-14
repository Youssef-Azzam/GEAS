"""Build the master Phase 1 end-to-end control notebook.

The generated notebook is intentionally a cockpit rather than a linear demo:
run the common setup/configuration section every time, then toggle whichever
phase sections you want to execute.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "28_Master_Phase1_End_to_End_Control_Notebook.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def write_notebook(cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)


def build() -> None:
    cells = [
        md(
            """
            # Master Phase 1 End-to-End Control Notebook

            This is the single control notebook for everything implemented so far in the Phase 1 digital twin pipeline.

            Run the **Common Setup and Configuration** section every time. After that, choose the phase sections you want by changing the `RUN` flags in the configuration cell. For example, if you only want to regenerate scenarios and solver results, set `RUN_PHASE4=True`, keep earlier phases `False`, and keep `AUTO_REFRESH_AFTER_PHASE4=True` so Phase 5, GNN export, and the `/final-twin` dashboard payload are rebuilt after the solver finishes.

            The notebook is snapshot-safe. Each phase writes a new timestamped snapshot unless you explicitly provide a snapshot id. It does not mutate raw data.
            """
        ),
        md(
            """
            ## How depot loads work in Phase 4

            The project currently has 9 accepted depot mappings. The scenario ensemble covers all 9 depots across the 500-scenario set. A depot-targeted scenario activates the selected target depot plus public EV ambient demand in the relevant region; it does **not** automatically place all 9 depot peaks into every single scenario unless the scenario-generation logic is extended to a global simultaneous-depot family.

            That is usually the right default for sensitivity and planning studies because it lets us isolate depot-specific stress, public-EV stress, uncertainty alternatives, and repair cases. If you want a future scenario family where all 9 depots peak simultaneously, add it as a new Phase 4 scenario family rather than silently changing the existing depot-targeted semantics.
            """
        ),
        md(
            """
            ## Common Setup and Configuration

            Always run the next two cells. The first cell is deliberately large: it is the notebook-level control surface for the implemented pipeline. The public variables here cover paths, run toggles, source selection, phase snapshot overrides, topology settings, solver size, ETA settings, dashboard rebuild settings, and advanced scenario-family overrides.
            """
        ),
        code(
            r"""
            from __future__ import annotations

            import json
            import os
            import subprocess
            import time
            from concurrent.futures import ThreadPoolExecutor
            from pathlib import Path

            import pandas as pd
            from IPython.display import HTML, display

            # ======================================================================================
            # MASTER CONFIGURATION
            # ======================================================================================
            # Edit this cell first. Then run only the phase sections you want.
            #
            # Common examples:
            # 1. Only rerun 500 scenarios and refresh dashboard:
            #    RUN_PHASE4=True, RUN_PHASE5=False, RUN_GNN_EXPORT=False, RUN_DASHBOARD_PAYLOAD=False,
            #    AUTO_REFRESH_AFTER_PHASE4=True.
            # 2. Only rebuild dashboard from current latest snapshots:
            #    RUN_DASHBOARD_PAYLOAD=True, all phase RUN flags False.
            # 3. Full expensive rebuild:
            #    RUN_PHASE0=True through RUN_PHASE5=True, RUN_GNN_EXPORT=True, RUN_DASHBOARD_PAYLOAD=True.
            # ======================================================================================

            CONFIG = {
                "PATHS": {
                    "PROJECT_ROOT": str(Path(os.environ.get("GEAS_PROJECT_ROOT", ".")).resolve()),
                    "EXTERNAL_RAW_ROOT": str(Path(os.environ.get("GEAS_LEGACY_DATA_ROOT", "data")).resolve()),
                    "OS_OPEN_ROADS_GPKG": str(Path(os.environ.get("GEAS_PROJECT_ROOT", ".")).resolve() / "data/Data/oproad_gb.gpkg"),
                    "DEPOT_MAPPING_PATH": str(Path(os.environ.get("GEAS_PROJECT_ROOT", ".")).resolve() / "bridge/depot_to_ukpn_final_v2.csv"),
                    "DASHBOARD_PAYLOAD_ROOT": "",  # empty means dashboard/public/data/final-twin
                },
                "RUN": {
                    "RUN_PHASE0": False,
                    "RUN_PHASE1": False,
                    "RUN_PHASE2": False,
                    "RUN_PHASE3": False,
                    "RUN_PHASE3_5": False,
                    "RUN_PHASE3_6": False,
                    "RUN_PHASE3_7": False,
                    "RUN_PHASE3_8": False,
                    "RUN_PHASE4": False,
                    "RUN_PHASE5": False,
                    "RUN_GNN_EXPORT": False,
                    "RUN_DASHBOARD_PAYLOAD": False,
                    "RUN_TARGETED_TESTS": False,
                },
                "AUTO": {
                    "AUTO_REFRESH_AFTER_PHASE4": True,
                    "AUTO_RUN_PHASE5_AFTER_PHASE4": True,
                    "AUTO_EXPORT_GNN_AFTER_PHASE4": True,
                    "AUTO_BUILD_DASHBOARD_AFTER_PHASE4": True,
                    "AUTO_BUILD_DASHBOARD_AFTER_TOPOLOGY": True,
                },
                "PHASE0": {
                    "SELECTED_SOURCE_FOLDERS": ["1- OptimizePrime", "2- SimBench", "3- UKPN", "5-Dundee"],
                    "INCLUDE_OPTIONAL_ACN": False,
                    "COMPUTE_CHECKSUMS_ENABLED": True,
                    "SAMPLE_ROWS": 1000,
                },
                "PHASE1": {
                    "RERUN_PHASE0_PREREQUISITE": False,
                    "CANONICAL_SNAPSHOT_ID": None,
                    "INCLUDE_OPTIONAL_ACN": False,
                    "COMPUTE_CHECKSUMS_ENABLED": True,
                },
                "PHASE2": {
                    "CANONICAL_SNAPSHOT_ID": None,
                    "GRAPH_SNAPSHOT_ID": None,
                    "PUBLIC_STATION_SECONDARY_THRESHOLD_KM": 2.5,
                    "PUBLIC_STATION_PRIMARY_FALLBACK_THRESHOLD_KM": 10.0,
                },
                "PHASE3": {
                    "GRAPH_SNAPSHOT_ID": None,
                    "CANONICAL_SNAPSHOT_ID": None,
                    "BRIDGE_SNAPSHOT_ID": None,
                },
                "PHASE3_5": {
                    "BRIDGE_SNAPSHOT_ID": None,
                    "TOPOLOGY_SNAPSHOT_ID": None,
                    "REGION_LIMIT": None,
                },
                "PHASE3_6": {
                    "TOPOLOGY35_SNAPSHOT_ID": None,
                    "TOPOLOGY36_SNAPSHOT_ID": None,
                    "MAX_REGIONS": None,
                },
                "PHASE3_7": {
                    "TOPOLOGY36_SNAPSHOT_ID": None,
                    "TOPOLOGY37_SNAPSHOT_ID": None,
                    "MAX_REGIONS": None,
                    "MAX_TERMINALS_PER_REGION": 220,
                    "ROAD_BUFFER_M": 1800.0,
                },
                "PHASE3_8": {
                    "TOPOLOGY37_SNAPSHOT_ID": None,
                    "TOPOLOGY38_SNAPSHOT_ID": None,
                    "MAX_REGIONS": None,
                },
                "PHASE4": {
                    "BRIDGE_SNAPSHOT_ID": None,
                    "TOPOLOGY_SNAPSHOT_ID": None,
                    "TOPOLOGY_SOURCE": "phase3_8",  # auto, phase3_8, phase3_7, phase3_6, phase3_5, none
                    "SCENARIO_BATCH_ID": None,
                    "TARGET_COUNT": 500,
                    "HORIZON_STEPS": 48,
                    "TIME_RESOLUTION_MINUTES": 30,
                    "TIME_GRID_START_UTC": "2026-01-15T00:00:00Z",
                    "RUN_SOLVER": True,
                    "LAST_MEASURED_SECONDS_FOR_500_SCENARIOS": 2838.7,
                    "PROGRESS_REFRESH_SECONDS": 5,
                },
                "PHASE5": {
                    "VALIDATION_SNAPSHOT_ID": None,
                    "SCENARIO_BATCH_ID": None,
                    "TOPOLOGY36_SNAPSHOT_ID": None,  # kept for backwards-compatible function signature
                },
                "GNN": {
                    "EXPORT_SNAPSHOT_ID": None,
                    "TOPOLOGY36_SNAPSHOT_ID": None,
                    "SCENARIO_BATCH_ID": None,
                    "VALIDATION_SNAPSHOT_ID": None,
                },
                "TESTS": {
                    "PYTEST_ARGS": [
                        "tests/test_phase3_8_electrical_topology.py",
                        "tests/test_phase4_scenario_solver.py",
                        "tests/test_phase5_validation.py",
                        "tests/test_final_dashboard_and_gnn.py",
                        "-q",
                        "-p",
                        "no:cacheprovider",
                    ],
                    "RUN_ESLINT": True,
                },
                "ADVANCED_PHASE4": {
                    "POWER_FACTOR_OVERRIDE": None,
                    "SCENARIO_FAMILY_OVERRIDES": {
                        # Example:
                        # "stress_boundary": {"depot_ev_multiplier": 2.2, "public_ev_multiplier": 2.5}
                    },
                },
            }

            PROJECT_ROOT = Path(CONFIG["PATHS"]["PROJECT_ROOT"])
            os.chdir(PROJECT_ROOT)
            print(f"Working directory: {Path.cwd()}")
            print(f"External raw root: {CONFIG['PATHS']['EXTERNAL_RAW_ROOT']}")
            """
        ),
        code(
            r"""
            from src.config import get_config
            from src.orchestration.phase0 import run_phase0_inventory
            from src.orchestration.phase1_rebuild import run_phase1_rebuild
            from src.orchestration.phase2 import run_phase2, load_phase2_summary
            from src.orchestration.phase3 import run_phase3, load_phase3_summary
            from src.orchestration.phase3_5 import run_phase3_5, load_phase3_5_summary
            from src.orchestration.phase3_6 import run_phase3_6, load_phase3_6_summary
            from src.orchestration.phase3_7 import run_phase3_7, load_phase3_7_summary
            from src.orchestration.phase3_8 import run_phase3_8, load_phase3_8_summary
            from src.orchestration.phase4 import run_phase4, load_phase4_summary
            from src.orchestration.phase5 import run_phase5, load_phase5_validation_summary
            from src.phase5.gnn_export import export_gnn_training_graph
            from src.visualization.final_twin_payload import build_final_twin_dashboard_payload
            import src.phase4.scenario_solver as scenario_solver_module

            config = get_config()
            config.external_raw_root = Path(CONFIG["PATHS"]["EXTERNAL_RAW_ROOT"])

            PIPELINE_RESULTS = {}

            def latest_json(path: Path) -> dict:
                if not path.exists():
                    return {}
                return json.loads(path.read_text(encoding="utf-8"))

            def show_dict(title: str, payload: dict):
                print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
                display(pd.DataFrame([payload]).T.rename(columns={0: "value"}))

            def show_latest_snapshot_pointers():
                pointers = {
                    "phase0_registry": config.implementation_root / "registry" / "latest_snapshot.json",
                    "phase1_canonical": config.implementation_root / "canonical" / "latest_snapshot.json",
                    "phase2_graph": config.implementation_root / "graph" / "ukpn" / "latest_snapshot.json",
                    "phase3_bridge": config.implementation_root / "bridge" / "phase3" / "latest_snapshot.json",
                    "phase3_5": config.implementation_root / "topology" / "phase3_5" / "latest_snapshot.json",
                    "phase3_6": config.implementation_root / "topology" / "phase3_6" / "latest_snapshot.json",
                    "phase3_7": config.implementation_root / "topology" / "phase3_7" / "latest_snapshot.json",
                    "phase3_8": config.implementation_root / "topology" / "phase3_8" / "latest_snapshot.json",
                    "phase4_solver": config.implementation_root / "solver" / "latest_snapshot.json",
                    "phase5_validation": config.implementation_root / "validation" / "phase5" / "latest_snapshot.json",
                    "gnn_export": config.implementation_root / "gnn" / "phase1" / "latest_snapshot.json",
                }
                rows = []
                for label, path in pointers.items():
                    payload = latest_json(path)
                    rows.append({
                        "layer": label,
                        "exists": path.exists(),
                        "snapshot_id": payload.get("snapshot_id")
                        or payload.get("canonical_snapshot_id")
                        or payload.get("graph_snapshot_id")
                        or payload.get("bridge_snapshot_id")
                        or payload.get("topology38_snapshot_id")
                        or payload.get("topology37_snapshot_id")
                        or payload.get("topology36_snapshot_id")
                        or payload.get("topology_snapshot_id")
                        or payload.get("scenario_batch_id")
                        or payload.get("validation_snapshot_id")
                        or payload.get("gnn_export_snapshot_id")
                        or "",
                        "path": str(path),
                    })
                display(pd.DataFrame(rows))

            def apply_advanced_phase4_overrides():
                power_factor = CONFIG["ADVANCED_PHASE4"].get("POWER_FACTOR_OVERRIDE")
                if power_factor is not None:
                    scenario_solver_module.DEFAULT_POWER_FACTOR = float(power_factor)
                    print(f"Applied DEFAULT_POWER_FACTOR override: {scenario_solver_module.DEFAULT_POWER_FACTOR}")
                for family, overrides in CONFIG["ADVANCED_PHASE4"].get("SCENARIO_FAMILY_OVERRIDES", {}).items():
                    if family not in scenario_solver_module.SCENARIO_FAMILY_CONFIG:
                        raise KeyError(f"Unknown scenario family override: {family}")
                    scenario_solver_module.SCENARIO_FAMILY_CONFIG[family].update(overrides)
                    print(f"Applied scenario family override for {family}: {overrides}")

            show_latest_snapshot_pointers()
            """
        ),
        md(
            """
            ## Phase 0: external raw inventory

            Phase 0 scans the numbered external raw folders, fingerprints files, builds registries, and keeps raw data external and immutable. Run this only when raw inputs change or when you intentionally want a new inventory snapshot.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE0"]:
                result = run_phase0_inventory(
                    config,
                    selected_source_folders=CONFIG["PHASE0"]["SELECTED_SOURCE_FOLDERS"],
                    include_optional=CONFIG["PHASE0"]["INCLUDE_OPTIONAL_ACN"],
                    compute_checksums_enabled=CONFIG["PHASE0"]["COMPUTE_CHECKSUMS_ENABLED"],
                    sample_rows=CONFIG["PHASE0"]["SAMPLE_ROWS"],
                )
                PIPELINE_RESULTS["phase0"] = result
                show_dict("Phase 0 result", {"snapshot_id": result["snapshot_id"], **result["counts"]})
            else:
                print("Phase 0 skipped. Using latest registry pointer if downstream phases need it.")
            """
        ),
        md(
            """
            ## Phase 1: lossless canonicalization

            Phase 1 turns raw-source families into canonical tables while preserving lineage. This can be disk-heavy and time-heavy, so keep it disabled unless you need a fresh canonical snapshot.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE1"]:
                result = run_phase1_rebuild(
                    config,
                    selected_source_folders=CONFIG["PHASE0"]["SELECTED_SOURCE_FOLDERS"],
                    include_optional=CONFIG["PHASE1"]["INCLUDE_OPTIONAL_ACN"],
                    compute_checksums_enabled=CONFIG["PHASE1"]["COMPUTE_CHECKSUMS_ENABLED"],
                    rerun_phase0=CONFIG["PHASE1"]["RERUN_PHASE0_PREREQUISITE"],
                    canonical_snapshot_id=CONFIG["PHASE1"]["CANONICAL_SNAPSHOT_ID"],
                )
                PIPELINE_RESULTS["phase1"] = result
                show_dict("Phase 1 canonicalization result", result["phase1"]["counts"])
            else:
                print("Phase 1 skipped. Existing canonical snapshot remains active.")
            """
        ),
        md(
            """
            ## Phase 2: UKPN observed graph

            Phase 2 builds the observed UKPN graph context and attaches depots/public stations to UKPN regions. This is graph context, not yet the final executable low-voltage feeder.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE2"]:
                result = run_phase2(
                    config,
                    canonical_snapshot_id=CONFIG["PHASE2"]["CANONICAL_SNAPSHOT_ID"],
                    graph_snapshot_id=CONFIG["PHASE2"]["GRAPH_SNAPSHOT_ID"],
                    depot_mapping_path=Path(CONFIG["PATHS"]["DEPOT_MAPPING_PATH"]),
                    public_station_secondary_threshold_km=CONFIG["PHASE2"]["PUBLIC_STATION_SECONDARY_THRESHOLD_KM"],
                    public_station_primary_fallback_threshold_km=CONFIG["PHASE2"]["PUBLIC_STATION_PRIMARY_FALLBACK_THRESHOLD_KM"],
                )
                PIPELINE_RESULTS["phase2"] = result
                show_dict("Phase 2 graph result", result["summary"])
                display(load_phase2_summary(config)["graph_qa_report"])
            else:
                print("Phase 2 skipped.")
            """
        ),
        md(
            """
            ## Phase 3: bridges and regional SimBench completion decisions

            Phase 3 creates explicit bridges rather than fake native keys: depot-to-UKPN, public station-to-UKPN, UKPN-region-to-SimBench, and asset placement decisions.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE3"]:
                result = run_phase3(
                    config,
                    graph_snapshot_id=CONFIG["PHASE3"]["GRAPH_SNAPSHOT_ID"],
                    canonical_snapshot_id=CONFIG["PHASE3"]["CANONICAL_SNAPSHOT_ID"],
                    bridge_snapshot_id=CONFIG["PHASE3"]["BRIDGE_SNAPSHOT_ID"],
                    depot_mapping_path=Path(CONFIG["PATHS"]["DEPOT_MAPPING_PATH"]),
                )
                PIPELINE_RESULTS["phase3"] = result
                show_dict("Phase 3 bridge result", result["summary"])
                display(load_phase3_summary(config)["phase3_bridge_qa_report"])
            else:
                print("Phase 3 skipped.")
            """
        ),
        md(
            """
            ## Phase 3.5 to Phase 3.8: executable topology stack

            These sections progressively turn bridge decisions into a GNN/dashboard/solver topology:

            - Phase 3.5 materializes representative SimBench feeder topology.
            - Phase 3.6 adds synthetic underground cable tables and one-PCC asset placement.
            - Phase 3.7 uses OS Open Roads as route-corridor geometry.
            - Phase 3.8 compresses road vertices into electrical nodes and adds explicit service/PCC edges for every asset.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE3_5"]:
                result = run_phase3_5(
                    config,
                    bridge_snapshot_id=CONFIG["PHASE3_5"]["BRIDGE_SNAPSHOT_ID"],
                    topology_snapshot_id=CONFIG["PHASE3_5"]["TOPOLOGY_SNAPSHOT_ID"],
                    region_limit=CONFIG["PHASE3_5"]["REGION_LIMIT"],
                )
                PIPELINE_RESULTS["phase3_5"] = result
                show_dict("Phase 3.5 materialization result", result["summary"])
                display(load_phase3_5_summary(config)["phase3_5_topology_qa_report"])
            else:
                print("Phase 3.5 skipped.")

            if CONFIG["RUN"]["RUN_PHASE3_6"]:
                result = run_phase3_6(
                    config,
                    topology35_snapshot_id=CONFIG["PHASE3_6"]["TOPOLOGY35_SNAPSHOT_ID"],
                    topology36_snapshot_id=CONFIG["PHASE3_6"]["TOPOLOGY36_SNAPSHOT_ID"],
                    max_regions=CONFIG["PHASE3_6"]["MAX_REGIONS"],
                )
                PIPELINE_RESULTS["phase3_6"] = result
                show_dict("Phase 3.6 synthetic cable result", result["summary"])
                display(load_phase3_6_summary(config)["qa_report"])
            else:
                print("Phase 3.6 skipped.")

            if CONFIG["RUN"]["RUN_PHASE3_7"]:
                result = run_phase3_7(
                    config,
                    road_gpkg_path=Path(CONFIG["PATHS"]["OS_OPEN_ROADS_GPKG"]),
                    topology36_snapshot_id=CONFIG["PHASE3_7"]["TOPOLOGY36_SNAPSHOT_ID"],
                    topology37_snapshot_id=CONFIG["PHASE3_7"]["TOPOLOGY37_SNAPSHOT_ID"],
                    max_regions=CONFIG["PHASE3_7"]["MAX_REGIONS"],
                    max_terminals_per_region=CONFIG["PHASE3_7"]["MAX_TERMINALS_PER_REGION"],
                    road_buffer_m=CONFIG["PHASE3_7"]["ROAD_BUFFER_M"],
                )
                PIPELINE_RESULTS["phase3_7"] = result
                show_dict("Phase 3.7 road-constrained result", result["summary"])
                display(load_phase3_7_summary(config)["qa_report"])
            else:
                print("Phase 3.7 skipped.")

            if CONFIG["RUN"]["RUN_PHASE3_8"]:
                result = run_phase3_8(
                    config,
                    topology37_snapshot_id=CONFIG["PHASE3_8"]["TOPOLOGY37_SNAPSHOT_ID"],
                    topology38_snapshot_id=CONFIG["PHASE3_8"]["TOPOLOGY38_SNAPSHOT_ID"],
                    max_regions=CONFIG["PHASE3_8"]["MAX_REGIONS"],
                )
                PIPELINE_RESULTS["phase3_8"] = result
                show_dict("Phase 3.8 electrical-node result", result["summary"])
                display(load_phase3_8_summary(config)["qa_report"])
            else:
                print("Phase 3.8 skipped.")
            """
        ),
        md(
            """
            ## Phase 4: scenario generation, injections, pandapower solver, and repair

            This is the expensive simulation section. By default it creates 500 scenarios, 48 half-hour steps, uses Phase 3.8 topology, runs the balanced AC power-flow solver, and writes scenario/solver snapshots. If `AUTO_REFRESH_AFTER_PHASE4=True`, the notebook will later refresh Phase 5, GNN export, and dashboard payload so the dashboard sees the new scenario outputs.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_PHASE4"]:
                apply_advanced_phase4_overrides()
                phase4_cfg = CONFIG["PHASE4"]
                estimated_seconds = (
                    phase4_cfg["LAST_MEASURED_SECONDS_FOR_500_SCENARIOS"]
                    * (phase4_cfg["TARGET_COUNT"] / 500)
                    * (phase4_cfg["HORIZON_STEPS"] / 48)
                )
                try:
                    import ipywidgets as widgets
                    progress = widgets.FloatProgress(value=0, min=0, max=1, description="Phase 4")
                    status = widgets.HTML(value="Starting Phase 4 solver...")
                    display(progress, status)
                except Exception:
                    widgets = None
                    progress = None
                    status = None

                def _run_phase4():
                    return run_phase4(
                        config,
                        bridge_snapshot_id=phase4_cfg["BRIDGE_SNAPSHOT_ID"],
                        topology_snapshot_id=phase4_cfg["TOPOLOGY_SNAPSHOT_ID"],
                        topology_source=phase4_cfg["TOPOLOGY_SOURCE"],
                        scenario_batch_id=phase4_cfg["SCENARIO_BATCH_ID"],
                        target_count=phase4_cfg["TARGET_COUNT"],
                        horizon_steps=phase4_cfg["HORIZON_STEPS"],
                        time_resolution_minutes=phase4_cfg["TIME_RESOLUTION_MINUTES"],
                        time_grid_start_utc=phase4_cfg["TIME_GRID_START_UTC"],
                        run_solver=phase4_cfg["RUN_SOLVER"],
                    )

                started = time.time()
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_run_phase4)
                    while not future.done():
                        elapsed = time.time() - started
                        fraction = min(elapsed / max(estimated_seconds, 1), 0.995)
                        remaining = max(estimated_seconds - elapsed, 0)
                        message = (
                            f"<b>Elapsed:</b> {elapsed/60:.1f} min &nbsp; "
                            f"<b>ETA:</b> {remaining/60:.1f} min &nbsp; "
                            f"<b>Estimate:</b> {fraction*100:.1f}%"
                        )
                        if progress is not None:
                            progress.value = fraction
                        if status is not None:
                            status.value = message
                        else:
                            print(message)
                        time.sleep(phase4_cfg["PROGRESS_REFRESH_SECONDS"])
                    result = future.result()

                elapsed = time.time() - started
                if progress is not None:
                    progress.value = 1
                if status is not None:
                    status.value = f"<b>Phase 4 completed in {elapsed/60:.1f} minutes.</b>"
                PIPELINE_RESULTS["phase4"] = result
                show_dict("Phase 4 result", result["summary"])
                display(load_phase4_summary(config)["phase4_qa_report"])
            else:
                print("Phase 4 skipped.")
            """
        ),
        md(
            """
            ## Phase 5: validation, calibration, uncertainty, and readiness gates

            Phase 5 is not a cosmetic report. It is the acceptance layer: it validates raw/canonical/graph/bridge/topology/scenario/solver outputs, checks calibration targets, propagates uncertainty, writes readiness gates, and generates limitation statements.
            """
        ),
        code(
            r"""
            should_run_phase5 = CONFIG["RUN"]["RUN_PHASE5"] or (
                CONFIG["RUN"]["RUN_PHASE4"]
                and CONFIG["AUTO"]["AUTO_REFRESH_AFTER_PHASE4"]
                and CONFIG["AUTO"]["AUTO_RUN_PHASE5_AFTER_PHASE4"]
            )

            if should_run_phase5:
                result = run_phase5(
                    config,
                    validation_snapshot_id=CONFIG["PHASE5"]["VALIDATION_SNAPSHOT_ID"],
                    scenario_batch_id=CONFIG["PHASE5"]["SCENARIO_BATCH_ID"],
                    topology36_snapshot_id=CONFIG["PHASE5"]["TOPOLOGY36_SNAPSHOT_ID"],
                )
                PIPELINE_RESULTS["phase5"] = result
                show_dict("Phase 5 result", result["summary"])
                phase5 = load_phase5_validation_summary(config)
                display(phase5["readiness_gates"])
                display(phase5["phase5_validation_report"])
                display(phase5["model_limitations"])
            else:
                print("Phase 5 skipped.")
            """
        ),
        md(
            """
            ## GNN export

            This writes stable node IDs, edge index, edge features, labels from solver stress outputs, split hints, and lineage. If you reran Phase 4 and refreshed Phase 5, run this before rebuilding the dashboard payload.
            """
        ),
        code(
            r"""
            should_export_gnn = CONFIG["RUN"]["RUN_GNN_EXPORT"] or (
                CONFIG["RUN"]["RUN_PHASE4"]
                and CONFIG["AUTO"]["AUTO_REFRESH_AFTER_PHASE4"]
                and CONFIG["AUTO"]["AUTO_EXPORT_GNN_AFTER_PHASE4"]
            )

            if should_export_gnn:
                result = export_gnn_training_graph(
                    implementation_root=config.implementation_root,
                    export_snapshot_id=CONFIG["GNN"]["EXPORT_SNAPSHOT_ID"],
                    topology36_snapshot_id=CONFIG["GNN"]["TOPOLOGY36_SNAPSHOT_ID"],
                    scenario_batch_id=CONFIG["GNN"]["SCENARIO_BATCH_ID"],
                    validation_snapshot_id=CONFIG["GNN"]["VALIDATION_SNAPSHOT_ID"],
                )
                PIPELINE_RESULTS["gnn"] = result
                show_dict("GNN export result", result["summary"])
            else:
                print("GNN export skipped.")
            """
        ),
        md(
            """
            ## Final dashboard payload

            This writes the static lazy-loaded payload under `dashboard/public/data/final-twin` by default. Running this cell is what makes new solver/scenario/topology outputs visible in `/final-twin`.
            """
        ),
        code(
            r"""
            should_build_dashboard = (
                CONFIG["RUN"]["RUN_DASHBOARD_PAYLOAD"]
                or (
                    CONFIG["RUN"]["RUN_PHASE4"]
                    and CONFIG["AUTO"]["AUTO_REFRESH_AFTER_PHASE4"]
                    and CONFIG["AUTO"]["AUTO_BUILD_DASHBOARD_AFTER_PHASE4"]
                )
                or (
                    (CONFIG["RUN"]["RUN_PHASE3_6"] or CONFIG["RUN"]["RUN_PHASE3_7"] or CONFIG["RUN"]["RUN_PHASE3_8"])
                    and CONFIG["AUTO"]["AUTO_BUILD_DASHBOARD_AFTER_TOPOLOGY"]
                )
            )

            if should_build_dashboard:
                output_root = CONFIG["PATHS"]["DASHBOARD_PAYLOAD_ROOT"]
                result = build_final_twin_dashboard_payload(
                    project_root=config.project_root,
                    implementation_root=config.implementation_root,
                    output_root=Path(output_root) if output_root else None,
                )
                PIPELINE_RESULTS["dashboard"] = result
                show_dict("Final dashboard payload result", result["summary"])
                print("Dashboard payload root:", result["payload_root"])
                print("Run the dashboard with: cd dashboard; npm run dev; then open /final-twin")
            else:
                print("Dashboard payload rebuild skipped.")
            """
        ),
        md(
            """
            ## Verification tests

            This optional section runs the targeted Python tests and frontend lint checks for the latest Phase 3.8, Phase 4, Phase 5, GNN, and dashboard contracts.
            """
        ),
        code(
            r"""
            if CONFIG["RUN"]["RUN_TARGETED_TESTS"]:
                pytest_cmd = [str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "pytest", *CONFIG["TESTS"]["PYTEST_ARGS"]]
                print("Running:", " ".join(pytest_cmd))
                subprocess.run(pytest_cmd, cwd=PROJECT_ROOT, check=True)
                if CONFIG["TESTS"]["RUN_ESLINT"]:
                    eslint_cmd = ["npx", "eslint", "src/App.jsx", "src/components/FinalTwin/FinalTwinExplorer.jsx", "src/data/loadFinalTwin.js"]
                    print("Running:", " ".join(eslint_cmd))
                    subprocess.run(eslint_cmd, cwd=PROJECT_ROOT / "dashboard", check=True)
            else:
                print("Targeted tests skipped.")
            """
        ),
        md(
            """
            ## Final snapshot summary

            Run this cell at the end to see which snapshots are active now. This is the easiest way to confirm whether the dashboard has picked up the solver/topology/validation/GNN outputs you intended.
            """
        ),
        code(
            r"""
            show_latest_snapshot_pointers()

            final_manifest = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin" / "manifest.json"
            final_summary = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin" / "summary.json"
            if final_manifest.exists() and final_summary.exists():
                manifest = latest_json(final_manifest)
                summary = latest_json(final_summary)
                show_dict("Dashboard manifest snapshots", manifest.get("snapshots", {}))
                show_dict("Dashboard summary", {
                    "topology_source": summary.get("topology_source"),
                    "scenario_count": summary.get("scenario_count"),
                    "node_count": summary.get("node_count"),
                    "cable_count": summary.get("cable_count"),
                    "asset_count": summary.get("asset_count"),
                    "readiness_tier": summary.get("readiness_tier"),
                })
            """
        ),
    ]
    write_notebook(cells)


if __name__ == "__main__":
    build()
    print(NOTEBOOK_PATH)
