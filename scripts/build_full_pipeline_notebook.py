from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "16_Full_Digital_Twin_Pipeline.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        }
    )

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Full Digital Twin Pipeline\n\n"
            "This notebook is the single end-to-end execution surface for the **implemented** Digital Twin pipeline in this repository.\n\n"
            "If you run it from top to bottom, it rebuilds the flow from raw-data custody through the current final published artifact: the dashboard bundle.\n\n"
            "## What this notebook executes\n\n"
            "1. Phase 1 ingestion and validation artifacts\n"
            "2. Phase 2 canonicalization and quality reporting\n"
            "3. Phase 3 bridge-layer integration tables\n"
            "4. The v3 realization pass that produces scenario-ready SimBench surrogate placements\n"
            "5. Phase 4 scenario factory previews and the AC power-flow solver batch\n"
            "6. The final dashboard payload bundle used by the frontend\n\n"
            "## Important scope note\n\n"
            "The curriculum pack names the final implemented stage as the scenario/solver/dashboard phase. The separate Phase 5 validation specification in the markdown docs is not implemented as runnable code in this repo yet, so this notebook takes you to the actual current end of the executable pipeline.\n\n"
            "## How to use it\n\n"
            "- Run every cell in order.\n"
            "- Edit only the configuration cell if you want different paths, counts, or toggles.\n"
            "- No manual shell commands are required after the notebook starts.\n"
            "- If the raw lake does not already exist, the notebook can trigger Phase 1 acquisition from the configured source roots.\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell resolves the repository root, imports the real production modules, and exposes the constants that later cells will reuse."
        ),
        nbf.v4.new_code_cell(
            "from __future__ import annotations\n"
            "\n"
            "import json\n"
            "import os\n"
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n"
            "\n"
            "import pandas as pd\n"
            "from IPython.display import Markdown, display\n"
            "\n"
            "REPO_ROOT = Path.cwd()\n"
            "if not (REPO_ROOT / 'src').exists() and (REPO_ROOT.parent / 'src').exists():\n"
            "    REPO_ROOT = REPO_ROOT.parent\n"
            "assert (REPO_ROOT / 'src').exists(), 'Run this notebook from the repo root or the notebooks directory.'\n"
            "if str(REPO_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(REPO_ROOT))\n"
            "\n"
            "import src.config as config_module\n"
            "import src.orchestration.phase1 as phase1_orch\n"
            "import src.orchestration.phase2 as phase2_orch\n"
            "import src.orchestration.phase3 as phase3_orch\n"
            "import src.orchestration.phase4 as phase4_orch\n"
            "import src.orchestration.phase5 as phase5_orch\n"
            "import scenario_factory.injection_builder_v3 as injection_builder_v3\n"
            "import scenario_factory.scenario_generator_v3 as scenario_generator_v3\n"
            "import scenario_factory.time_harmonization_v2 as time_harmonization_v2\n"
            "import dashboard.build_dashboard_payload_v3_presentation as dashboard_builder_v3\n"
            "\n"
            "pd.set_option('display.max_columns', 200)\n"
            "pd.set_option('display.width', 200)\n"
            "print('REPO_ROOT =', REPO_ROOT)\n"
            "print('raw lake exists =', (REPO_ROOT / 'raw').exists())"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "This is the only cell you should edit.\n\n"
            "It contains:\n"
            "- path overrides\n"
            "- stage execution toggles\n"
            "- preview choices for inspections\n"
            "- the main runtime constants already defined in the codebase, surfaced here so you can review or override them in one place"
        ),
        nbf.v4.new_code_cell(
            "RAW_LAKE_EXISTS = (REPO_ROOT / 'raw').exists()\n"
            "\n"
            "CONFIG = {\n"
            "    'paths': {\n"
            "        'repo_root': REPO_ROOT,\n"
            "        'optimise_prime_data_path': Path(os.getenv('OPTIMISE_PRIME_DATA_PATH', str(Path.cwd() / 'data'))),\n"
            "    },\n"
            "    'run_flags': {\n"
            "        'phase1': True,\n"
            "        'phase2': True,\n"
            "        'phase3_bridge': True,\n"
            "        'phase3_realization_v3': True,\n"
            "        'phase4_solver': True,\n"
            "        'phase5_dashboard_bundle': True,\n"
            "    },\n"
            "    'phase1': {\n"
            "        'selected_sources': phase1_orch.DEFAULT_PHASE1_SOURCES.copy(),\n"
            "        'force_acquire': not RAW_LAKE_EXISTS,\n"
            "    },\n"
            "    'phase4': {\n"
            "        'target_count': 50,\n"
            "        'preview_manifest_row_index': 0,\n"
            "    },\n"
            "    'inspection': {\n"
            "        'selected_depot': 'Camden',\n"
            "        'preview_rows': 10,\n"
            "    },\n"
            "    'constants': {\n"
            "        'phase1_default_sources': phase1_orch.DEFAULT_PHASE1_SOURCES.copy(),\n"
            "        'scenario_baseline_families': scenario_generator_v3.BASELINE_FAMILIES.copy(),\n"
            "        'scenario_targeted_families': list(scenario_generator_v3.TARGETED_FAMILIES),\n"
            "        'canonical_resolution_minutes': time_harmonization_v2.CANONICAL_RESOLUTION_MINUTES,\n"
            "        'default_scenario_date_utc': str(time_harmonization_v2.DEFAULT_SCENARIO_DATE),\n"
            "        'default_power_factor': injection_builder_v3.DEFAULT_PF,\n"
            "        'dashboard_voltage_thresholds': dashboard_builder_v3.VOLTAGE_THRESHOLDS.copy(),\n"
            "        'dashboard_node_type_style': dashboard_builder_v3.NODE_TYPE_STYLE.copy(),\n"
            "    },\n"
            "}\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Helpers\n\n"
            "These helpers keep the stage cells readable.\n\n"
            "- `fresh_config()` resets the singleton config so any path override in `CONFIG` is respected.\n"
            "- `run_stage()` times a stage, stores its status, and keeps the notebook output compact.\n"
            "- `show_paths()` renders artifact locations after each stage."
        ),
        nbf.v4.new_code_cell(
            "PIPELINE_RESULTS = {}\n"
            "PIPELINE_STAGE_LOG = []\n"
            "\n"
            "def fresh_config():\n"
            "    os.environ['OPTIMISE_PRIME_DATA_PATH'] = str(CONFIG['paths']['optimise_prime_data_path'])\n"
            "    config_module._config_instance = None\n"
            "    return config_module.get_config()\n"
            "\n"
            "def run_stage(stage_name, enabled, fn):\n"
            "    print('\\n' + '=' * 88)\n"
            "    print(stage_name)\n"
            "    print('=' * 88)\n"
            "    if not enabled:\n"
            "        print('Skipped. Existing artifacts will be loaded instead.')\n"
            "        PIPELINE_STAGE_LOG.append({'stage': stage_name, 'status': 'skipped', 'seconds': 0.0})\n"
            "        return None\n"
            "    start = time.perf_counter()\n"
            "    result = fn()\n"
            "    elapsed = time.perf_counter() - start\n"
            "    PIPELINE_STAGE_LOG.append({'stage': stage_name, 'status': 'completed', 'seconds': round(elapsed, 2)})\n"
            "    print(f'Completed in {elapsed:,.2f} seconds')\n"
            "    return result\n"
            "\n"
            "def show_paths(paths):\n"
            "    frame = pd.DataFrame([\n"
            "        {'artifact': name, 'path': str(path), 'exists': Path(path).exists()}\n"
            "        for name, path in paths.items()\n"
            "    ])\n"
            "    display(frame)\n"
            "    return frame\n"
            "\n"
            "def load_json(path):\n"
            "    with open(path, 'r', encoding='utf-8') as handle:\n"
            "        return json.load(handle)\n"
            "\n"
            "def preview(frame, rows=None):\n"
            "    rows = rows or CONFIG['inspection']['preview_rows']\n"
            "    display(frame.head(rows))\n"
            "    return frame.head(rows)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 1 - Ingestion and Validation\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase1.run_phase1()`\n"
            "- `src.orchestration.phase1.load_phase1_inventory()`\n"
            "- Internally this stage calls `scan_raw_lake()`, `build_schema_registry()`, and `build_ingestion_report()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Optionally acquires raw source files from the configured upstream data roots.\n"
            "2. Rebuilds the raw-lake layout and validates path availability.\n"
            "3. Fingerprints every raw file into the schema registry.\n"
            "4. Scans the raw lake into a flat manifest with file counts, sizes, and row counts.\n"
            "5. Builds the human-readable and machine-readable ingestion validation reports.\n\n"
            "This stage is the trust anchor for everything downstream."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase1_acquire = bool(CONFIG['phase1']['force_acquire'] or not config.raw_lake_path.exists())\n"
            "phase1_result = run_stage(\n"
            "    'Phase 1 ingestion and validation',\n"
            "    CONFIG['run_flags']['phase1'],\n"
            "    lambda: phase1_orch.run_phase1(\n"
            "        config=config,\n"
            "        selected_sources=CONFIG['phase1']['selected_sources'],\n"
            "        acquire=phase1_acquire,\n"
            "    ),\n"
            ")\n"
            "phase1_inventory = phase1_orch.load_phase1_inventory(config)\n"
            "PIPELINE_RESULTS['phase1'] = phase1_inventory"
        ),
        nbf.v4.new_code_cell(
            "display(Markdown(f\"**Phase 1 acquire executed:** `{phase1_acquire}`\"))\n"
            "preview(pd.DataFrame(phase1_inventory['source_rows']))\n"
            "display(pd.DataFrame([phase1_inventory['report'].get('totals', {})]))\n"
            "show_paths(phase1_inventory['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 2 - Canonicalization\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase2.run_phase2()`\n"
            "- `src.orchestration.phase2.load_phase2_summary()`\n"
            "- Internally this stage calls `write_simbench_tables()`, `write_optimise_prime_tables()`, `write_ukpn_tables()`, `write_companion_artifacts()`, and `write_quality_reports()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Reads each source family from the raw lake.\n"
            "2. Normalizes units, timestamps, identifiers, and semantic meanings into canonical entities.\n"
            "3. Writes the canonical parquet tables family by family.\n"
            "4. Generates SQL, DBML, and data-dictionary companion artifacts.\n"
            "5. Runs canonical data-quality checks and writes summary reports."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "run_stage('Phase 2 canonicalization', CONFIG['run_flags']['phase2'], lambda: phase2_orch.run_phase2(config))\n"
            "phase2_summary = phase2_orch.load_phase2_summary(config)\n"
            "PIPELINE_RESULTS['phase2'] = phase2_summary"
        ),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    'overall_status': phase2_summary['quality']['overall_status'],\n"
            "    'table_count': phase2_summary['summary']['table_count'],\n"
            "    'critical_issues': phase2_summary['quality']['issue_summary'].get('critical', 0),\n"
            "    'warning_issues': phase2_summary['quality']['issue_summary'].get('warning', 0),\n"
            "}]))\n"
            "preview(pd.DataFrame(phase2_summary['family_row_rollup']))\n"
            "show_paths(phase2_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 - Bridge Layer Integration\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase3.run_phase3()`\n"
            "- `src.orchestration.phase3.load_phase3_summary()`\n"
            "- Internally this stage calls `src.bridge.phase3.run_phase3_bridge_layer()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Loads canonical depot, vehicle, building, UKPN, and SimBench tables.\n"
            "2. Reconstructs depot evidence and candidate UKPN context with geographic and feature scoring.\n"
            "3. Selects representative assignments with confidence and manual-review tracking.\n"
            "4. Writes integration tables that link depots, sockets, UKPN context, SimBench nodes, and background load series.\n"
            "5. Produces validation reports, candidate rankings, and a manual-review queue."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "run_stage('Phase 3 bridge layer', CONFIG['run_flags']['phase3_bridge'], lambda: phase3_orch.run_phase3(config))\n"
            "phase3_summary = phase3_orch.load_phase3_summary(config)\n"
            "PIPELINE_RESULTS['phase3'] = phase3_summary"
        ),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    'overall_status': phase3_summary['validation']['overall_status'],\n"
            "    'digital_twin_target': phase3_summary['validation']['digital_twin_target'],\n"
            "    **phase3_summary['validation']['summary'],\n"
            "}]))\n"
            "show_paths(phase3_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3b - v3 Realization for Scenario-Ready Surrogates\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase4.run_phase4_realization()`\n"
            "- `src.orchestration.phase4.load_phase4_realization_summary()`\n"
            "- Internally the realization script uses `build_simbench_network_features()`, `build_ukpn_context_features()`, `score_ukpn_to_simbench_v3()`, `place_depots_on_nodes_v3()`, and `build_final_archetype_v3()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Aggregates canonical SimBench networks into comparable surrogate features.\n"
            "2. Builds UKPN context features for each depot from the repaired bridge outputs.\n"
            "3. Scores UKPN contexts against SimBench archetypes with weighted similarity plus structural penalties.\n"
            "4. Screens candidate buses and bus-pairs for headroom and plausibility.\n"
            "5. Writes the final v3 surrogate-network and depot-node placement CSVs used by the scenario factory and solver."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "run_stage('Phase 3b v3 realization', CONFIG['run_flags']['phase3_realization_v3'], lambda: phase4_orch.run_phase4_realization(config))\n"
            "phase4_realization_summary = phase4_orch.load_phase4_realization_summary(config)\n"
            "PIPELINE_RESULTS['phase3_realization_v3'] = phase4_realization_summary"
        ),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame([phase4_realization_summary['summary']]))\n"
            "preview(phase4_realization_summary['node_final'][[\n"
            "    'depot_name',\n"
            "    'simbench_network_id',\n"
            "    'primary_injection_node',\n"
            "    'secondary_injection_node',\n"
            "    'candidate_mode',\n"
            "    'available_headroom_kva',\n"
            "    'capacity_plausibility_status',\n"
            "    'confidence',\n"
            "    'review_status',\n"
            "]])\n"
            "show_paths(phase4_realization_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 4a - Scenario Factory Preview\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase4.preview_phase4_inputs()`\n"
            "- Internally this uses `build_stage4_manifest_v3()`, `build_reference_inputs()`, and `build_scenario_injection_timeseries()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Builds a manifest of scenario families, depots, surrogate networks, and injection nodes.\n"
            "2. Loads the reference half-hour background and EV shape inputs.\n"
            "3. Builds one full scenario injection series as a concrete example.\n"
            "4. Splits total power across one or two injection nodes using the placement shares.\n"
            "5. Computes active and reactive power at the canonical 30-minute resolution."
        ),
        nbf.v4.new_code_cell(
            "phase4_input_preview = phase4_orch.preview_phase4_inputs(\n"
            "    target_count=CONFIG['phase4']['target_count'],\n"
            "    manifest_row_index=CONFIG['phase4']['preview_manifest_row_index'],\n"
            ")\n"
            "PIPELINE_RESULTS['phase4_preview'] = phase4_input_preview"
        ),
        nbf.v4.new_code_cell(
            "preview(phase4_input_preview['manifest'][[\n"
            "    'scenario_id',\n"
            "    'scenario_family',\n"
            "    'depot_name',\n"
            "    'simbench_network_id',\n"
            "    'primary_injection_node',\n"
            "    'secondary_injection_node',\n"
            "    'bridge_variant',\n"
            "    'confidence',\n"
            "]])\n"
            "display(pd.DataFrame([phase4_input_preview['manifest_row']]))\n"
            "preview(phase4_input_preview['injection_preview'][[\n"
            "    'time_utc',\n"
            "    'background_kw',\n"
            "    'ev_kw',\n"
            "    'total_kw',\n"
            "    'primary_kw',\n"
            "    'secondary_kw',\n"
            "    'primary_p_mw',\n"
            "    'secondary_p_mw',\n"
            "]])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 4b - AC Power-Flow Solver Batch\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase4.run_phase4_solver()`\n"
            "- `src.orchestration.phase4.load_phase4_solver_summary()`\n"
            "- Internally this uses `build_base_net()`, `run_solver_batch()`, and pandapower `runpp()` with Newton-Raphson first and BFSW fallback second.\n\n"
            "### What the algorithm does\n\n"
            "1. Writes the design report for the current solver batch.\n"
            "2. Rebuilds the scenario manifest and writes it to `scenarios/`.\n"
            "3. Reuses the selected SimBench surrogate feeder for each scenario.\n"
            "4. Injects the time-varying depot load into the selected bus or bus-pair.\n"
            "5. Solves each half-hour timestep and records voltage, thermal, and stress metrics.\n"
            "6. Labels each scenario as `safe`, `near`, `violation`, or `infeasible` and writes the summary outputs."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "run_stage(\n"
            "    'Phase 4 solver batch',\n"
            "    CONFIG['run_flags']['phase4_solver'],\n"
            "    lambda: phase4_orch.run_phase4_solver(config, target_count=CONFIG['phase4']['target_count']),\n"
            ")\n"
            "phase4_solver_summary = phase4_orch.load_phase4_solver_summary(config)\n"
            "PIPELINE_RESULTS['phase4_solver'] = phase4_solver_summary"
        ),
        nbf.v4.new_code_cell(
            "display(phase4_solver_summary['tier_counts'])\n"
            "display(phase4_solver_summary['scenario_family_counts'])\n"
            "preview(phase4_solver_summary['summary'][[\n"
            "    'scenario_id',\n"
            "    'scenario_family',\n"
            "    'depot_name',\n"
            "    'overall_tier',\n"
            "    'stress_max',\n"
            "    'v_min',\n"
            "    'max_line_loading',\n"
            "    'max_trafo_loading',\n"
            "    'confidence_score',\n"
            "    'review_status',\n"
            "]])\n"
            "show_paths(phase4_solver_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 5 - Dashboard Bundle Build\n\n"
            "### Functions used\n\n"
            "- `src.orchestration.phase5.run_phase5_dashboard_bundle()`\n"
            "- `src.orchestration.phase5.load_phase5_dashboard_summary()`\n"
            "- Internally this uses `build_bundle()`, `clone_geometry_for_depot()`, `build_vehicle_presence_timeline()`, and `build_recent_events()`.\n\n"
            "### What the algorithm does\n\n"
            "1. Reads the final bridge outputs, manifest, solver summary, and solver time series.\n"
            "2. Clones surrogate feeder geometry around each depot's UKPN anchor.\n"
            "3. Builds scenario JSON payloads with stress metrics, topology order, and telemetry-derived activity summaries.\n"
            "4. Writes the dashboard contract files (`manifest.json`, `nodes.json`, `edges.json`, `scenarios.json`, and per-scenario payloads).\n"
            "5. Preserves the representative-twin disclaimer all the way into the frontend bundle."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "run_stage('Phase 5 dashboard bundle', CONFIG['run_flags']['phase5_dashboard_bundle'], lambda: phase5_orch.run_phase5_dashboard_bundle(config))\n"
            "phase5_dashboard_summary = phase5_orch.load_phase5_dashboard_summary(config)\n"
            "PIPELINE_RESULTS['phase5_dashboard'] = phase5_dashboard_summary"
        ),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    'dataset': phase5_dashboard_summary['manifest']['dataset'],\n"
            "    'n_scenarios': phase5_dashboard_summary['manifest']['n_scenarios'],\n"
            "    'n_buses': phase5_dashboard_summary['manifest']['n_buses'],\n"
            "    'n_lines': phase5_dashboard_summary['manifest']['n_lines'],\n"
            "    'n_trafos': phase5_dashboard_summary['manifest']['n_trafos'],\n"
            "}]))\n"
            "display(pd.DataFrame([phase5_dashboard_summary['kpis']]))\n"
            "preview(phase5_dashboard_summary['scenarios'][[\n"
            "    'scenario_id',\n"
            "    'scenario_family',\n"
            "    'depot_name',\n"
            "    'overall_tier',\n"
            "    'stress_max',\n"
            "    'confidence_score',\n"
            "    'review_status',\n"
            "]])\n"
            "show_paths(phase5_dashboard_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Final End-to-End Status\n\n"
            "This final cell condenses the whole notebook into one execution summary and then inspects one depot in the final bundle so you can confirm the pipeline landed all the way at the frontend contract."
        ),
        nbf.v4.new_code_cell(
            "selected_depot = CONFIG['inspection']['selected_depot']\n"
            "stage_log = pd.DataFrame(PIPELINE_STAGE_LOG)\n"
            "display(stage_log)\n"
            "\n"
            "bundle_scenarios = phase5_dashboard_summary['scenarios']\n"
            "selected_bundle_rows = bundle_scenarios[bundle_scenarios['depot_name'] == selected_depot].copy()\n"
            "display(Markdown(f\"**Selected depot:** `{selected_depot}`\"))\n"
            "preview(selected_bundle_rows[[\n"
            "    'scenario_id',\n"
            "    'scenario_family',\n"
            "    'simbench_network_id',\n"
            "    'overall_tier',\n"
            "    'stress_max',\n"
            "    'max_line_loading',\n"
            "    'max_trafo_loading',\n"
            "    'confidence_score',\n"
            "    'review_status',\n"
            "]])\n"
            "\n"
            "artifact_map = pd.DataFrame([\n"
            "    {'stage': 'phase1', 'key_artifact': 'ingestion report', 'path': str(phase1_inventory['paths']['report_markdown'])},\n"
            "    {'stage': 'phase2', 'key_artifact': 'canonical quality report', 'path': str(phase2_summary['paths']['quality_markdown'])},\n"
            "    {'stage': 'phase3', 'key_artifact': 'bridge validation report', 'path': str(phase3_summary['paths']['validation_markdown'])},\n"
            "    {'stage': 'phase3b', 'key_artifact': 'depot to SimBench node final v3', 'path': str(phase4_realization_summary['paths']['node_final_csv'])},\n"
            "    {'stage': 'phase4', 'key_artifact': 'scenario summary csv', 'path': str(phase4_solver_summary['paths']['summary_csv'])},\n"
            "    {'stage': 'phase5', 'key_artifact': 'dashboard manifest', 'path': str(phase5_dashboard_summary['paths']['manifest_json'])},\n"
            "])\n"
            "display(artifact_map)\n"
            "\n"
            "display(Markdown('**Pipeline objective reached:** raw custody -> canonical model -> bridge layer -> scenario solve -> dashboard payload.'))"
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    path = build_notebook()
    print(path)
