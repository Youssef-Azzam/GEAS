from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "20_Phase4_Scenario_Solver.ipynb"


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
            "# Phase 4 Scenario, Injection, Solver, and Repair Execution\n\n"
            "This notebook is the end-to-end execution surface for the rebuilt Phase 4 implementation described in `latex/main.tex`.\n\n"
            "Phase 4 is the point where the hybrid twin stops being only a data model and becomes executable. It consumes the Phase 3 bridge/completion snapshot plus the Phase 3.5 materialized representative feeder bus placements, builds a canonical 30-minute scenario time grid, constructs depot and public EV injections, instantiates selected SimBench networks, runs pandapower AC power flow, records convergence/stress metrics, and writes repair-action logs.\n\n"
            "The notebook intentionally calls production orchestration code. That matters because the notebook should be a transparent runbook, not a second implementation that drifts away from the CLI."
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 4 Architecture\n\n"
            "The mental model is: Phase 3 tells us **which region and surrogate completion owns each asset**, Phase 3.5 gives those placements **materialized feeder buses**, and Phase 4 tells us **what happens over time** when loads are injected.\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            "    A[Phase 3 bridge snapshot] --> B[Phase 3.5 materialized bus placements]\n"
            "    B --> C[Scenario factory]\n"
            "    D[Canonical Optimise Prime profiles] --> E[Depot background and EV shapes]\n"
            "    F[Dundee behavioural prior] --> G[Public EV temporal shape]\n"
            "    H[Public station inventory bridges] --> I[Public EV spatial pressure]\n"
            "    J[Canonical SimBench mixed-all] --> K[Pandapower network factory]\n"
            "    C --> L[Scenario manifest]\n"
            "    E --> M[30-minute injections]\n"
            "    G --> M\n"
            "    I --> M\n"
            "    L --> M\n"
            "    K --> N[AC power-flow solver]\n"
            "    M --> N\n"
            "    N --> O[Stress metrics and convergence logs]\n"
            "    N --> P[Repair actions]\n"
            "    O --> Q[Phase 5 validation inputs]\n"
            "    P --> Q\n"
            "```\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell prepares the notebook runtime.\n\n"
            "It resolves the repository root, adds it to `sys.path`, imports the real Phase 4 orchestration functions, and configures pandas. There is no solver logic here. The actual work stays in `src/phase4/scenario_solver.py` and `src/orchestration/phase4.py` so the CLI, tests, and notebook all share one implementation."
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
            "import matplotlib.pyplot as plt\n"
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
            "from src.orchestration.phase4 import load_phase4_summary, run_phase4\n"
            "\n"
            "pd.set_option('display.max_columns', 260)\n"
            "pd.set_option('display.width', 260)\n"
            "print('REPO_ROOT =', REPO_ROOT)"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "This cell is the notebook control panel.\n\n"
            "The default settings run the full Phase 4 MVP batch: 50 scenarios, 48 half-hour time steps, and pandapower enabled. That is the production-grade Phase 4 run used for internal engineering planning. If you only want to inspect the latest existing run, set `RUN_PHASE4 = False` before executing the notebook.\n\n"
            "The external raw root is included because global configuration expects it, but Phase 4 does not read raw files directly. It consumes Phase 1 canonical outputs and Phase 3 bridge outputs."
        ),
        nbf.v4.new_code_cell(
            "CONFIG = {\n"
            "    'external_raw_root': Path(os.environ.get('GEAS_LEGACY_DATA_ROOT', str(Path.cwd() / 'data'))),\n"
            "    'implementation_root': Path(os.environ.get('GEAS_IMPLEMENTATION_ROOT', str(Path.cwd() / 'implementation_root'))),\n"
            "    'bridge_snapshot_id': '',\n"
            "    'topology_snapshot_id': '',\n"
            "    'scenario_batch_id': '',\n"
            "    'target_count': 50,\n"
            "    'horizon_steps': 48,\n"
            "    'time_resolution_minutes': 30,\n"
            "    'time_grid_start_utc': '2026-01-15T00:00:00Z',\n"
            "    'run_solver': True,\n"
            "    'preview_rows': 10,\n"
            "}\n"
            "RUN_PHASE4 = True\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Notebook Helpers\n\n"
            "These helpers keep execution readable.\n\n"
            "`fresh_config()` resets the config singleton and points it at the external raw root. `run_stage()` adds timing around the real production call. `show_paths()` turns path dictionaries into a checkable table so we can immediately see which artefacts were written."
        ),
        nbf.v4.new_code_cell(
            "PIPELINE_RESULTS = {}\n"
            "PIPELINE_STAGE_LOG = []\n"
            "\n"
            "def fresh_config():\n"
            "    os.environ['EXTERNAL_RAW_DATA_ROOT'] = str(CONFIG['external_raw_root'])\n"
            "    config_module._config_instance = None\n"
            "    return config_module.get_config()\n"
            "\n"
            "def run_stage(stage_name, fn):\n"
            "    print('\\n' + '=' * 100)\n"
            "    print(stage_name)\n"
            "    print('=' * 100)\n"
            "    start = time.perf_counter()\n"
            "    result = fn()\n"
            "    elapsed = time.perf_counter() - start\n"
            "    PIPELINE_STAGE_LOG.append({'stage': stage_name, 'seconds': round(elapsed, 2)})\n"
            "    print(f'Completed in {elapsed:,.2f} seconds')\n"
            "    return result\n"
            "\n"
            "def show_paths(paths):\n"
            "    frame = pd.DataFrame([\n"
            "        {'artifact': key, 'path': str(value), 'exists': Path(value).exists()}\n"
            "        for key, value in paths.items()\n"
            "    ])\n"
            "    display(frame)\n"
            "    return frame\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Inspect Phase 3 Input Metadata\n\n"
            "Phase 4 must start from an explicit bridge snapshot. This cell reads the latest Phase 3 bridge metadata and shows the upstream graph/canonical lineage.\n\n"
            "This is the lineage chain we care about: raw data was preserved in Phase 0, canonicalized in Phase 1, graph-constructed in Phase 2, bridge-completed in Phase 3, and now turned into solver-ready scenarios in Phase 4."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "latest_bridge_path = config.implementation_root / 'bridge' / 'phase3' / 'latest_snapshot.json'\n"
            "latest_bridge_meta = json.loads(latest_bridge_path.read_text(encoding='utf-8'))\n"
            "display(pd.DataFrame([latest_bridge_meta]))\n"
            "resolved_bridge_snapshot_id = CONFIG['bridge_snapshot_id'] or latest_bridge_meta['bridge_snapshot_id']\n"
            "print('Resolved bridge snapshot id =', resolved_bridge_snapshot_id)"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 4 Execution\n\n"
            "This is the main execution cell. It calls `run_phase4()`, which delegates to the rebuilt scenario/solver engine.\n\n"
            "The production runner performs the following operations:\n\n"
            "1. Load the selected Phase 3 bridge tables: depot bridge, public station bridge, region completion, and asset node placements.\n"
            "2. Build the source-to-canonical time policy matrix.\n"
            "3. Build a canonical 30-minute UTC grid.\n"
            "4. Build depot background, depot EV, public EV, and baseline profile shapes from canonical sources where possible, with explicit deterministic fallbacks where source detail is unavailable.\n"
            "5. Generate 50 scenario rows across base, historical replay, unmanaged, smart, public EV pressure, uncertainty, stress, and repair families.\n"
            "6. Allocate active/reactive load injections onto SimBench nodes selected by Phase 3 placement.\n"
            "7. Instantiate pandapower networks from canonical SimBench mixed-all tables.\n"
            "8. Run AC power flow and fallback attempts.\n"
            "9. Apply the repair layer for repair-enabled stress cases.\n"
            "10. Write scenario, solver, QA, data dictionary, and status artefacts."
        ),
        nbf.v4.new_code_cell(
            "if RUN_PHASE4:\n"
            "    config = fresh_config()\n"
            "    phase4_result = run_stage(\n"
            "        'Phase 4 scenario generation, AC PF solver, and repair',\n"
            "        lambda: run_phase4(\n"
            "            config,\n"
            "            bridge_snapshot_id=CONFIG['bridge_snapshot_id'] or None,\n"
            "            topology_snapshot_id=CONFIG['topology_snapshot_id'] or None,\n"
            "            scenario_batch_id=CONFIG['scenario_batch_id'] or None,\n"
            "            target_count=CONFIG['target_count'],\n"
            "            horizon_steps=CONFIG['horizon_steps'],\n"
            "            time_resolution_minutes=CONFIG['time_resolution_minutes'],\n"
            "            time_grid_start_utc=CONFIG['time_grid_start_utc'],\n"
            "            run_solver=CONFIG['run_solver'],\n"
            "        ),\n"
            "    )\n"
            "else:\n"
            "    phase4_result = None\n"
            "PIPELINE_RESULTS['phase4'] = phase4_result\n"
            "phase4_result"
        ),
        nbf.v4.new_markdown_cell(
            "## Load the Active Phase 4 Snapshot\n\n"
            "This cell loads the completed Phase 4 artefacts. If the previous cell ran, this will load the snapshot it just created. If `RUN_PHASE4 = False`, this loads the latest existing snapshot from `implementation_root/solver/latest_snapshot.json`.\n\n"
            "The loader intentionally returns both dataframes and paths so the notebook can inspect both content and storage contract."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "scenario_batch_id = phase4_result['scenario_batch_id'] if phase4_result else None\n"
            "phase4_summary = load_phase4_summary(config, scenario_batch_id=scenario_batch_id)\n"
            "display(pd.DataFrame([phase4_summary['summary']]))\n"
            "display(phase4_summary['phase4_qa_report'])\n"
            "show_paths(phase4_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Scenario Manifest\n\n"
            "The scenario manifest is the control table for Phase 4. Each row is one scenario to solve, with explicit references to the UKPN region, selected SimBench network, target depot where applicable, policy multipliers, repair settings, and upstream snapshot lineage.\n\n"
            "This table is the reason the solver can be repeated: every scenario is a row, not notebook state."
        ),
        nbf.v4.new_code_cell(
            "scenario_manifest = phase4_summary['scenario_manifest']\n"
            "display(scenario_manifest.head(CONFIG['preview_rows']))\n"
            "display(scenario_manifest['scenario_family'].value_counts().rename_axis('scenario_family').reset_index(name='count'))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Source Time Policy and Canonical Time Grid\n\n"
            "Phase 4 does not pretend every source has the same time semantics. This cell inspects the source-to-canonical time policy matrix and the generated 30-minute UTC grid.\n\n"
            "The policy matrix documents how Optimise Prime, UKPN, SimBench, and Dundee/public EV timing is interpreted before it becomes scenario load."
        ),
        nbf.v4.new_code_cell(
            "scenario_root = phase4_summary['paths']['scenario_root']\n"
            "source_time_policy = pd.read_csv(scenario_root / 'source_time_policy.csv')\n"
            "time_grid = pd.read_csv(scenario_root / 'time_grid.csv')\n"
            "display(source_time_policy)\n"
            "display(time_grid.head(CONFIG['preview_rows']))\n"
            "display(time_grid.tail(3))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Dundee-Derived Public EV Behaviour Prior\n\n"
            "This is the key behavioural refinement for public charging realism.\n\n"
            "Earlier MVP logic used Dundee mostly as a **start-hour energy distribution**: sessions starting in a given hour made that hour look busier. That was useful, but too shallow because a 15-minute top-up and a 10-hour overnight stay should not affect only the start hour.\n\n"
            "The current Phase 4 implementation is duration-aware. It parses Dundee session start/end/duration and energy, groups sessions by start slot and occupied duration, and spreads each group's energy across the occupied 30-minute slots. The final public EV shape blends two observed signals:\n\n"
            "1. **Energy shape**: where the kWh actually falls after spreading sessions across their durations.\n"
            "2. **Occupancy shape**: how many sessions occupy each slot, which captures dwell-time pressure even when instantaneous energy is moderate.\n\n"
            "This still does **not** claim Dundee is London/local UKPN truth. Dundee remains a behavioural prior. The UKPN public station inventory gives the spatial scaffold and rated-power proxy; Dundee gives the time-varying charging behaviour; Phase 3 gives the UKPN/SimBench node placement."
        ),
        nbf.v4.new_code_cell(
            "public_ev_profile = pd.read_csv(scenario_root / 'public_ev_behaviour_profile.csv')\n"
            "display(public_ev_profile.head(CONFIG['preview_rows']))\n"
            "profile_meta = public_ev_profile.iloc[0][[\n"
            "    'profile_source',\n"
            "    'dundee_sessions_used',\n"
            "    'dundee_parts_used',\n"
            "    'median_duration_hours',\n"
            "    'p90_duration_hours',\n"
            "    'median_energy_kwh',\n"
            "    'p90_energy_kwh',\n"
            "    'dominant_connector_class',\n"
            "    'rapid_dc_energy_share',\n"
            "    'ac_fast_energy_share',\n"
            "]]\n"
            "display(profile_meta.to_frame('value'))\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(12, 4))\n"
            "ax.plot(public_ev_profile['step'], public_ev_profile['public_ev_shape'], label='Blended public EV shape', linewidth=2.8)\n"
            "ax.plot(public_ev_profile['step'], public_ev_profile['public_ev_energy_shape'], label='Duration-aware energy shape', alpha=0.75)\n"
            "ax.plot(public_ev_profile['step'], public_ev_profile['public_ev_occupancy_shape'], label='Occupancy shape', alpha=0.75)\n"
            "ax.set_title('Dundee-derived public EV behavioural prior')\n"
            "ax.set_xlabel('30-minute step')\n"
            "ax.set_ylabel('normalized pressure')\n"
            "ax.legend()\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Injection Time Series\n\n"
            "This table is the scenario-level load ledger. For each scenario and time step, it records baseline multiplier, depot background load, depot EV load, public EV load, total incremental load, policy labels, and reactive-power assumption.\n\n"
            "The exact Phase 4 injection equation is:\n\n"
            "`P_total(n,t,omega) = P_baseline(n,t,omega) + P_depot_background(n,t,omega) + P_depot_ev(n,t,omega) + P_public_ev(n,t,omega)`\n\n"
            "The solver receives nodal rows after these scenario-level components are assigned to the completed SimBench nodes selected in Phase 3."
        ),
        nbf.v4.new_code_cell(
            "injection_timeseries = pd.read_csv(scenario_root / 'injection_timeseries.csv')\n"
            "display(injection_timeseries.head(CONFIG['preview_rows']))\n"
            "component_totals = injection_timeseries[['depot_background_kw', 'depot_ev_kw', 'public_ev_kw', 'total_incremental_kw']].sum().rename('total_kw').reset_index().rename(columns={'index': 'component'})\n"
            "display(component_totals)\n"
            "\n"
            "family_curve = injection_timeseries.merge(scenario_manifest[['scenario_id', 'scenario_family']], on='scenario_id')\n"
            "family_curve = family_curve.groupby(['scenario_family', 'step'])[['depot_background_kw', 'depot_ev_kw', 'public_ev_kw']].mean().reset_index()\n"
            "fig, ax = plt.subplots(figsize=(12, 5))\n"
            "for family in family_curve['scenario_family'].unique():\n"
            "    subset = family_curve[family_curve['scenario_family'] == family]\n"
            "    ax.plot(subset['step'], subset['public_ev_kw'] + subset['depot_ev_kw'], label=family, alpha=0.75)\n"
            "ax.set_title('Average EV load by scenario family')\n"
            "ax.set_xlabel('30-minute step')\n"
            "ax.set_ylabel('EV load kW')\n"
            "ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Nodal Injections\n\n"
            "Nodal injections are what the solver actually consumes. Each row says: in this scenario and time step, add this component of active/reactive power to this SimBench node.\n\n"
            "The `component` field is important because it preserves accountability. Depot background, depot EV, and public EV ambient load remain separable all the way into the solver input."
        ),
        nbf.v4.new_code_cell(
            "nodal_injections = pd.read_csv(scenario_root / 'nodal_injections.csv')\n"
            "display(nodal_injections.head(CONFIG['preview_rows']))\n"
            "display(nodal_injections.groupby('component').agg(\n"
            "    rows=('scenario_id', 'count'),\n"
            "    active_power_kw=('active_power_kw', 'sum'),\n"
            "    mean_confidence=('confidence', 'mean'),\n"
            ").reset_index())\n"
            "display(nodal_injections.groupby('ukpn_region_id').agg(\n"
            "    rows=('scenario_id', 'count'),\n"
            "    active_power_kw=('active_power_kw', 'sum'),\n"
            ").sort_values('active_power_kw', ascending=False).head(CONFIG['preview_rows']).reset_index())\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Solver Results\n\n"
            "The solver output has two levels:\n\n"
            "- `solver_step_results`: one row per scenario and time step.\n"
            "- `solver_scenario_summary`: one row per scenario, summarising the worst voltage, worst loading, convergence rate, and overall stress tier.\n\n"
            "The tier labels are not Phase 5 validation claims. They are engineering stress classifications produced by Phase 4 so Phase 5 can calibrate and evaluate them."
        ),
        nbf.v4.new_code_cell(
            "solver_root = phase4_summary['paths']['solver_root']\n"
            "solver_steps = pd.read_csv(solver_root / 'solver_step_results.csv')\n"
            "solver_summary = phase4_summary['solver_scenario_summary']\n"
            "display(solver_steps.head(CONFIG['preview_rows']))\n"
            "display(solver_summary.head(CONFIG['preview_rows']))\n"
            "display(solver_summary['overall_tier'].value_counts().rename_axis('overall_tier').reset_index(name='count'))\n"
            "\n"
            "voltage_column = 'v_min_pu' if 'v_min_pu' in solver_summary.columns else 'worst_v_min_pu'\n"
            "loading_column = 'max_loading_percent' if 'max_loading_percent' in solver_summary.columns else 'worst_max_loading_percent'\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4))\n"
            "solver_summary[voltage_column].plot(kind='hist', bins=20, ax=axes[0], title='Worst minimum voltage by scenario')\n"
            "solver_summary[loading_column].plot(kind='hist', bins=20, ax=axes[1], title='Worst loading percent by scenario')\n"
            "axes[0].set_xlabel('p.u.')\n"
            "axes[1].set_xlabel('%')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Repair and Stress Metrics\n\n"
            "The repair layer is deliberately simple in Phase 4: it records whether a scenario needed repair and, for repair-enabled cases, attempts minimum EV curtailment scales before declaring a case unresolved.\n\n"
            "This is not full OPF. That is intentional. Phase 4 chooses AC power flow first, then transparent repair heuristics, and leaves full OPF for later extension once validation proves the model is stable."
        ),
        nbf.v4.new_code_cell(
            "repair_actions = phase4_summary['repair_actions']\n"
            "stress_metrics = phase4_summary['stress_metrics']\n"
            "display(repair_actions.head(CONFIG['preview_rows']))\n"
            "display(repair_actions['repair_status'].value_counts(dropna=False).rename_axis('repair_status').reset_index(name='count'))\n"
            "display(stress_metrics.sort_values('stress_max', ascending=False).head(CONFIG['preview_rows']))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Artefact Integrity Check\n\n"
            "This cell performs the same kind of safety check we want from a runbook: every core output must exist, open successfully, and satisfy the basic contract.\n\n"
            "If any assertion fails here, the Phase 4 snapshot should not be treated as complete."
        ),
        nbf.v4.new_code_cell(
            "required_paths = [\n"
            "    scenario_root / 'scenario_manifest.csv',\n"
            "    scenario_root / 'time_grid.csv',\n"
            "    scenario_root / 'source_time_policy.csv',\n"
            "    scenario_root / 'public_ev_behaviour_profile.csv',\n"
            "    scenario_root / 'injection_timeseries.csv',\n"
            "    scenario_root / 'nodal_injections.csv',\n"
            "    solver_root / 'solver_step_results.csv',\n"
            "    solver_root / 'solver_scenario_summary.csv',\n"
            "    solver_root / 'stress_metrics.csv',\n"
            "    solver_root / 'repair_actions.csv',\n"
            "    solver_root / 'convergence_log.csv',\n"
            "    phase4_summary['paths']['reports_root'] / 'phase4_qa_report.csv',\n"
            "    phase4_summary['paths']['docs_root'] / 'phase4_status_statement.md',\n"
            "]\n"
            "missing = [path for path in required_paths if not path.exists()]\n"
            "assert not missing, missing\n"
            "assert set(phase4_summary['phase4_qa_report']['status']) == {'pass'}\n"
            "assert len(scenario_manifest) >= 50\n"
            "assert len(time_grid) == 48\n"
            "assert len(public_ev_profile) == len(time_grid)\n"
            "assert len(injection_timeseries) == len(scenario_manifest) * len(time_grid)\n"
            "assert len(solver_steps) == len(scenario_manifest) * len(time_grid)\n"
            "assert injection_timeseries['depot_ev_kw'].sum() > 0\n"
            "assert injection_timeseries['public_ev_kw'].sum() > 0\n"
            "assert public_ev_profile['dundee_sessions_used'].iloc[0] > 0\n"
            "display(Markdown('**Phase 4 notebook gate passed. Scenario generation, injection construction, AC PF solving, repair logging, and QA artefacts are complete.**'))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Where We Are After Phase 4\n\n"
            "Phase 4 makes the representative hybrid grid executable. We can now run scenario batches, inject depot/public EV load, execute AC power flow, extract convergence/stress metrics, and produce repair logs.\n\n"
            "The important boundary is this: executable is not the same as validated. Phase 5 is still required for calibration against UKPN/Optimise Prime aggregate truth, uncertainty propagation, sensitivity analysis, and formal limitation statements.\n\n"
            "So the right status is: **ready for internal engineering scenario studies and Phase 5 validation**, but **not yet research-ready or release-ready**."
        ),
        nbf.v4.new_code_cell(
            "status_statement = (phase4_summary['paths']['docs_root'] / 'phase4_status_statement.md').read_text(encoding='utf-8')\n"
            "display(Markdown(status_statement))\n"
            "display(pd.DataFrame(PIPELINE_STAGE_LOG))\n"
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    print(build_notebook())
