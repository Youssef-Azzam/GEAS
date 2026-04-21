from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "21_Phase3_5_Representative_Feeder_Topology.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
    )

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Phase 3.5 Representative Feeder Topology Materialization\n\n"
            "This notebook is the end-to-end execution surface for Phase 3.5. It consumes the completed Phase 3 bridge snapshot and creates explicit representative feeder buses, feeder line edges, transformer edges, and materialized asset-to-bus placements.\n\n"
            "The important truth boundary is this: Phase 3.5 does **not** claim to discover hidden UKPN underground cable routes. It materializes representative surrogate topology from the selected SimBench completion so Phase 4 has a concrete graph to inject loads into. Display coordinates are labelled as surrogate geometry, while electrical lengths remain the original SimBench source lengths used by the solver."
        ),
        nbf.v4.new_markdown_cell(
            "## Architecture\n\n"
            "Phase 3.5 sits between bridge completion and scenario execution.\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            "    A[Phase 3 region to SimBench final] --> B[Phase 3.5 topology materialization plan]\n"
            "    C[Canonical SimBench nodes] --> D[Materialized feeder buses]\n"
            "    E[Canonical SimBench lines] --> F[Materialized feeder line edges]\n"
            "    G[Canonical SimBench transformers] --> H[Materialized transformer edges]\n"
            "    I[Phase 3 asset placements] --> J[Asset to materialized bus placements]\n"
            "    B --> D\n"
            "    B --> F\n"
            "    B --> H\n"
            "    D --> J\n"
            "    J --> K[Phase 4 nodal injections]\n"
            "    F --> L[Map and QA topology layer]\n"
            "    H --> L\n"
            "```\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell imports the real production orchestration code. The notebook is a runbook and inspection tool, not a second implementation."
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
            "from src.orchestration.phase3_5 import load_phase3_5_summary, run_phase3_5\n"
            "\n"
            "pd.set_option('display.max_columns', 260)\n"
            "pd.set_option('display.width', 260)\n"
            "print('REPO_ROOT =', REPO_ROOT)"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "The default run consumes the latest Phase 3 bridge snapshot and materializes every unresolved UKPN region. `region_limit` exists only for quick development smoke tests; leave it as `None` for the full engineering artefact."
        ),
        nbf.v4.new_code_cell(
            "CONFIG = {\n"
            "    'external_raw_root': Path(os.environ.get('GEAS_LEGACY_DATA_ROOT', str(Path.cwd() / 'data'))),\n"
            "    'bridge_snapshot_id': '',\n"
            "    'topology_snapshot_id': '',\n"
            "    'region_limit': None,\n"
            "    'preview_rows': 10,\n"
            "}\n"
            "RUN_PHASE3_5 = True\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Helpers\n\n"
            "These helpers reset configuration, time production calls, and show written paths. They are intentionally small so the notebook remains explainable."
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
            "    return frame"
        ),
        nbf.v4.new_markdown_cell(
            "## Inspect Phase 3 Input\n\n"
            "Before materializing anything, we inspect the latest Phase 3 bridge snapshot. This is the upstream contract: Phase 3 tells us which SimBench network each UKPN unresolved region should use and where assets were placed inside that completion."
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
            "## Run Phase 3.5\n\n"
            "This is the production execution cell. The runner performs these operations:\n\n"
            "1. Load Phase 3 region completion and asset placement outputs.\n"
            "2. Load canonical SimBench node, line, line type, transformer, transformer type, and coordinate tables.\n"
            "3. Build a materialization plan per UKPN unresolved region.\n"
            "4. Copy the selected SimBench network into a region-specific materialized feeder graph.\n"
            "5. Preserve SimBench electrical lengths for solver use.\n"
            "6. Generate surrogate display coordinates around the UKPN region centroid, clearly labelled as not observed cable routes.\n"
            "7. Map depot and public EV asset placements onto materialized buses.\n"
            "8. Flag critique-sensitive cases such as voltage transposition and depot split/multi-node placements for review.\n"
            "9. Write QA, data dictionary, status statement, latest snapshot pointer, CSV, and Parquet artefacts."
        ),
        nbf.v4.new_code_cell(
            "if RUN_PHASE3_5:\n"
            "    config = fresh_config()\n"
            "    phase3_5_result = run_stage(\n"
            "        'Phase 3.5 representative feeder topology materialization',\n"
            "        lambda: run_phase3_5(\n"
            "            config,\n"
            "            bridge_snapshot_id=CONFIG['bridge_snapshot_id'] or None,\n"
            "            topology_snapshot_id=CONFIG['topology_snapshot_id'] or None,\n"
            "            region_limit=CONFIG['region_limit'],\n"
            "        ),\n"
            "    )\n"
            "else:\n"
            "    phase3_5_result = None\n"
            "PIPELINE_RESULTS['phase3_5'] = phase3_5_result\n"
            "phase3_5_result"
        ),
        nbf.v4.new_markdown_cell(
            "## Load the Active Phase 3.5 Snapshot\n\n"
            "This cell loads the active snapshot, whether it was just created above or already existed. This is how we inspect the snapshot contract without relying on notebook variables."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "topology_snapshot_id = phase3_5_result['topology_snapshot_id'] if phase3_5_result else None\n"
            "phase3_5_summary = load_phase3_5_summary(config, topology_snapshot_id=topology_snapshot_id)\n"
            "display(pd.DataFrame([phase3_5_summary['summary']]))\n"
            "display(phase3_5_summary['phase3_5_topology_qa_report'])\n"
            "show_paths(phase3_5_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Materialization Plan\n\n"
            "The plan table is one row per UKPN unresolved region. It records the selected SimBench network, voltage compatibility review status, capacity context, embedding policy, and explicit model limitations. This table is where we prevent hidden claims: the plan says exactly what is surrogate and why."
        ),
        nbf.v4.new_code_cell(
            "plan = phase3_5_summary['region_topology_materialization_plan']\n"
            "display(plan.head(CONFIG['preview_rows']))\n"
            "display(plan['uk_voltage_compatibility_status'].value_counts().rename_axis('status').reset_index(name='count'))\n"
            "display(plan['simbench_network_id'].value_counts().head(15).rename_axis('simbench_network_id').reset_index(name='region_count'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Materialized Topology Summary\n\n"
            "This table summarizes the concrete topology created per UKPN region. It tells us how many materialized buses, feeder edges, transformers, and asset placements exist after materialization."
        ),
        nbf.v4.new_code_cell(
            "summary_by_region = phase3_5_summary['materialized_topology_summary_by_region']\n"
            "display(summary_by_region.head(CONFIG['preview_rows']))\n"
            "display(summary_by_region[['materialized_node_count', 'materialized_line_count', 'materialized_transformer_count', 'materialized_placement_count']].describe())\n"
            "\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4))\n"
            "summary_by_region['materialized_node_count'].plot(kind='hist', bins=30, ax=axes[0], title='Materialized bus count by region')\n"
            "summary_by_region['materialized_line_count'].plot(kind='hist', bins=30, ax=axes[1], title='Materialized feeder line count by region')\n"
            "axes[0].set_xlabel('nodes')\n"
            "axes[1].set_xlabel('lines')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## Asset-to-Bus Placements\n\n"
            "This table is the Phase 4 handoff. Each depot/public station placement now points to a materialized bus. Notice the `placement_truth_status` column: split or multi-node depot placements are flagged as review/reinforcement cases, not accepted physical PCC truth."
        ),
        nbf.v4.new_code_cell(
            "placements = phase3_5_summary['asset_to_materialized_bus_placements']\n"
            "display(placements.head(CONFIG['preview_rows']))\n"
            "display(placements['asset_type'].value_counts().rename_axis('asset_type').reset_index(name='count'))\n"
            "display(placements['placement_truth_status'].value_counts().rename_axis('placement_truth_status').reset_index(name='count'))\n"
            "display(placements[placements['review_required'].astype(str).str.lower().isin(['true', '1'])].head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## Review Queue\n\n"
            "The review queue is deliberately visible. It contains voltage transposition review items and placement review items that should not be silently solved away by Phase 4."
        ),
        nbf.v4.new_code_cell(
            "topology_root = phase3_5_summary['paths']['topology_root']\n"
            "review_queue = pd.read_csv(topology_root / 'materialized_topology_review_queue.csv')\n"
            "display(review_queue.head(CONFIG['preview_rows']))\n"
            "display(review_queue['review_scope'].value_counts().rename_axis('review_scope').reset_index(name='count'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Completion Statement\n\n"
            "Phase 3.5 is complete when all QA checks pass, materialized topology exists for every Phase 3 region, asset placements resolve to materialized buses, and critique-sensitive assumptions are explicitly labelled."
        ),
        nbf.v4.new_code_cell(
            "stage_log = pd.DataFrame(PIPELINE_STAGE_LOG)\n"
            "display(stage_log)\n"
            "qa = phase3_5_summary['phase3_5_topology_qa_report']\n"
            "if set(qa['status']) == {'pass'}:\n"
            "    display(Markdown('**Phase 3.5 execution gate passed.** Phase 4 can now consume materialized representative feeder bus placements.'))\n"
            "else:\n"
            "    display(Markdown('**Phase 3.5 execution gate failed.** Inspect QA failures before running Phase 4.'))\n"
            "display(Markdown((phase3_5_summary['paths']['status_statement_md']).read_text(encoding='utf-8')))"
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    path = build_notebook()
    print(path)
