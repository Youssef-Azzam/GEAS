from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "18_Phase2_UKPN_Observed_Graph.ipynb"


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
            "# Phase 2 UKPN Observed Graph Construction\n\n"
            "This notebook is the end-to-end execution surface for the rebuilt Phase 2 defined in `latex/main.tex`.\n\n"
            "Phase 2 is the **UKPN observed graph build**. It does not perform SimBench completion yet. Instead it takes the already rebuilt Phase 1 canonical snapshot and constructs the observed backbone that later phases depend on:\n\n"
            "1. UKPN context nodes such as licence areas, grid supply points, primary sites, primary transformers, secondary sites, and secondary transformers.\n"
            "2. Working-truth depot anchors carried forward from the reviewed depot-to-UKPN mapping.\n"
            "3. Public EV station anchors attached into UKPN context.\n"
            "4. Unresolved UKPN regions that later become the objects of regional SimBench completion.\n\n"
            "The notebook is intentionally verbose. Every execution cell is preceded by markdown that explains what the cell reads, what it writes, what assumptions it makes, and how its output feeds the next stage."
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell prepares the Python environment for notebook execution.\n\n"
            "It resolves the repo root, adds the repo to `sys.path`, imports the production orchestration modules, and configures pandas display settings so the graph artefact previews later in the notebook stay readable.\n\n"
            "No graph build happens here. This is only the import and runtime setup layer."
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
            "from IPython.display import IFrame, Markdown, display\n"
            "\n"
            "REPO_ROOT = Path.cwd()\n"
            "if not (REPO_ROOT / 'src').exists() and (REPO_ROOT.parent / 'src').exists():\n"
            "    REPO_ROOT = REPO_ROOT.parent\n"
            "assert (REPO_ROOT / 'src').exists(), 'Run this notebook from the repo root or the notebooks directory.'\n"
            "if str(REPO_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(REPO_ROOT))\n"
            "\n"
            "import src.config as config_module\n"
            "from src.orchestration.phase2 import load_phase2_summary, run_phase2\n"
            "from src.visualization.notebook_maps import build_phase2_graph_map\n"
            "\n"
            "pd.set_option('display.max_columns', 200)\n"
            "pd.set_option('display.width', 240)\n"
            "print('REPO_ROOT =', REPO_ROOT)"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "This cell centralizes the Phase 2 runtime choices.\n\n"
            "The key idea is that Phase 2 should remain reproducible and audit-friendly. Instead of scattering runtime constants throughout the notebook, the execution contract lives in one dictionary:\n\n"
            "- the authoritative external raw root used by upstream phases\n"
            "- the implementation root where rebuilt artefacts live\n"
            "- the Phase 1 canonical snapshot to read from, or blank for latest\n"
            "- the optional depot mapping path override\n"
            "- the attachment thresholds used when anchoring public EV stations\n"
            "- the number of preview rows shown in notebook inspection cells"
        ),
        nbf.v4.new_code_cell(
            "CONFIG = {\n"
            "    'external_raw_root': Path(os.environ.get('GEAS_LEGACY_DATA_ROOT', str(Path.cwd() / 'data'))),\n"
            "    'implementation_root': Path(os.environ.get('GEAS_IMPLEMENTATION_ROOT', str(Path.cwd() / 'implementation_root'))),\n"
            "    'canonical_snapshot_id': '',\n"
            "    'graph_snapshot_id': '',\n"
            "    'depot_mapping_path': Path(os.environ.get('GEAS_DEPOT_MAPPING_PATH', str(Path.cwd() / 'bridge' / 'depot_to_ukpn_final_v2.csv'))),\n"
            "    'public_station_secondary_threshold_km': 2.5,\n"
            "    'public_station_primary_fallback_threshold_km': 10.0,\n"
            "    'preview_rows': 10,\n"
            "    'map_max_public_stations': 5000,\n"
            "    'map_max_secondary_nodes': 2500,\n"
            "}\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Helper Utilities\n\n"
            "This cell defines notebook-only helpers that keep the rest of the notebook readable.\n\n"
            "`fresh_config()` resets the config singleton so the notebook can safely point the production configuration layer at the authoritative external raw root.\n\n"
            "`run_stage()` wraps the Phase 2 execution in timing output so you can see how long the real graph build took.\n\n"
            "`show_paths()` turns the produced artefact dictionary into a small dataframe so it is easy to see which files were written."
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
            "## Discover the Input Canonical Snapshot\n\n"
            "Before building the graph, this cell inspects the Phase 1 canonical snapshot metadata.\n\n"
            "That is important because Phase 2 is downstream of Phase 1. It should never silently guess what it is reading. The cell resolves the exact canonical snapshot that will be used, either from the explicit configuration value or from `implementation_root/canonical/latest_snapshot.json`.\n\n"
            "This gives you a concrete checkpoint before any Phase 2 write happens."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "latest_canonical_meta = json.loads((config.implementation_root / 'canonical' / 'latest_snapshot.json').read_text(encoding='utf-8'))\n"
            "resolved_canonical_snapshot_id = CONFIG['canonical_snapshot_id'] or latest_canonical_meta['canonical_snapshot_id']\n"
            "display(pd.DataFrame([latest_canonical_meta]))\n"
            "print('Resolved canonical snapshot id =', resolved_canonical_snapshot_id)"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 2 Execution\n\n"
            "This is the main execution cell.\n\n"
            "It runs the rebuilt Phase 2 production code, not a notebook-only reimplementation. The orchestration wrapper creates or reuses the implementation-root output directories, reads the selected Phase 1 canonical snapshot, constructs the UKPN observed graph, attaches depots and public EV stations, extracts unresolved regions, writes graph tables under `implementation_root/graph/ukpn/`, and generates QA plus documentation artefacts.\n\n"
            "The result dictionary that comes back from the runner is the authoritative summary of the run."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase2_result = run_stage(\n"
            "    'Phase 2 UKPN observed graph build',\n"
            "    lambda: run_phase2(\n"
            "        config,\n"
            "        canonical_snapshot_id=CONFIG['canonical_snapshot_id'] or None,\n"
            "        graph_snapshot_id=CONFIG['graph_snapshot_id'] or None,\n"
            "        depot_mapping_path=CONFIG['depot_mapping_path'],\n"
            "        public_station_secondary_threshold_km=CONFIG['public_station_secondary_threshold_km'],\n"
            "        public_station_primary_fallback_threshold_km=CONFIG['public_station_primary_fallback_threshold_km'],\n"
            "    ),\n"
            ")\n"
            "PIPELINE_RESULTS['phase2'] = phase2_result\n"
            "phase2_result"
        ),
        nbf.v4.new_markdown_cell(
            "## High-Level Run Summary\n\n"
            "This cell loads the notebook-friendly Phase 2 summary view.\n\n"
            "The orchestration loader reads the latest graph snapshot metadata, opens the summary JSON, the QA report, and the type-count tables, and packages them into a compact structure that is easier to inspect interactively than the raw files alone.\n\n"
            "Use this section first when validating that the graph build succeeded at the expected scale."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase2_summary = load_phase2_summary(config, graph_snapshot_id=phase2_result['graph_snapshot_id'])\n"
            "display(pd.DataFrame([phase2_summary['summary']]))\n"
            "display(phase2_summary['node_counts_by_type'])\n"
            "display(phase2_summary['edge_counts_by_type'])\n"
            "display(phase2_summary['graph_qa_report'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Graph Artefact Preview\n\n"
            "The next cell opens the concrete graph tables written by Phase 2.\n\n"
            "This matters because a successful summary alone is not enough. We also want to see that the actual persisted graph artefacts have the expected shape:\n\n"
            "- `nodes.csv` for the node inventory\n"
            "- `edges.csv` for engineering and attachment edges\n"
            "- `unresolved_regions.csv` for regional completion boundaries\n"
            "- `region_membership.csv` for the mapping from nodes to unresolved regions"
        ),
        nbf.v4.new_code_cell(
            "nodes_df = pd.read_csv(phase2_summary['paths']['nodes_csv'])\n"
            "edges_df = pd.read_csv(phase2_summary['paths']['edges_csv'])\n"
            "unresolved_regions_df = pd.read_csv(phase2_summary['paths']['unresolved_regions_csv'])\n"
            "region_membership_df = pd.read_csv(phase2_summary['paths']['region_membership_csv'])\n"
            "display(nodes_df.head(CONFIG['preview_rows']))\n"
            "display(edges_df.head(CONFIG['preview_rows']))\n"
            "display(unresolved_regions_df.head(CONFIG['preview_rows']))\n"
            "display(region_membership_df.head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## Attachment Inspection\n\n"
            "This cell focuses on the Phase 2 attachment surfaces that matter most for downstream realism.\n\n"
            "It filters the edge table down to depot attachments and public EV station attachments, then shows the attachment counts and a preview of the actual rows.\n\n"
            "This is the fastest way to confirm that:\n\n"
            "- all 9 fixed working-truth depots landed in the observed graph\n"
            "- public EV stations were spatially anchored into UKPN context\n"
            "- the edge attributes and confidence fields survived into the persisted outputs"
        ),
        nbf.v4.new_code_cell(
            "depot_attachment_edges = edges_df[edges_df['edge_type'] == 'depot_attachment'].copy()\n"
            "public_station_attachment_edges = edges_df[edges_df['edge_type'] == 'public_station_attachment'].copy()\n"
            "display(Markdown(f\"**Depot attachments:** `{len(depot_attachment_edges)}`\"))\n"
            "display(Markdown(f\"**Public station attachments:** `{len(public_station_attachment_edges)}`\"))\n"
            "display(depot_attachment_edges.head(CONFIG['preview_rows']))\n"
            "display(public_station_attachment_edges.head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## Unresolved Region Inspection\n\n"
            "This cell zooms in on the unresolved-region registry.\n\n"
            "Phase 2 is successful only if it leaves behind explicit region objects for later completion. Those are the units that Phase 3 and beyond should operate on when selecting surrogate SimBench networks and placing depots plus public EV demand jointly.\n\n"
            "The preview below shows the region descriptors and the membership rows that make those regions explicit."
        ),
        nbf.v4.new_code_cell(
            "display(unresolved_regions_df[['ukpn_region_id', 'boundary_node_type', 'boundary_display_name', 'licence_area', 'secondary_site_count', 'secondary_transformer_count', 'depot_count', 'public_station_count', 'member_node_count']].head(CONFIG['preview_rows']))\n"
            "display(region_membership_df.groupby(['ukpn_region_id', 'membership_reason']).size().rename('count').reset_index().head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## Interactive Phase 2 Map\n\n"
            "This cell builds a standalone interactive HTML map from the Phase 2 graph outputs and embeds it directly in the notebook.\n\n"
            "The map is intentionally **not** the production dashboard. It is a notebook exploration surface that lets us inspect the actual Phase 2 artefacts without changing the existing UI. The layers are designed to stay responsive:\n\n"
            "- unresolved UKPN region centroids, sized by member-node count and colored by licence area\n"
            "- all 9 depot anchors, with depot attachment lines where coordinates exist\n"
            "- a deterministic sample of public EV station anchors\n"
            "- all high-level GSP/grid/primary nodes\n"
            "- a deterministic sample of secondary sites and secondary transformers\n\n"
            "Use the Plotly legend to turn layers on/off. The saved HTML file is written under `implementation_root/visualizations/` so it can also be opened outside the notebook."
        ),
        nbf.v4.new_code_cell(
            "phase2_map_output = CONFIG['implementation_root'] / 'visualizations' / f\"phase2_ukpn_observed_graph_{phase2_result['graph_snapshot_id']}.html\"\n"
            "phase2_map = build_phase2_graph_map(\n"
            "    nodes=nodes_df,\n"
            "    edges=edges_df,\n"
            "    unresolved_regions=unresolved_regions_df,\n"
            "    output_path=phase2_map_output,\n"
            "    max_public_stations=CONFIG['map_max_public_stations'],\n"
            "    max_secondary_nodes=CONFIG['map_max_secondary_nodes'],\n"
            ")\n"
            "display(pd.DataFrame([{'layer': key, 'mapped_rows': value} for key, value in phase2_map['layer_counts'].items()]))\n"
            "display(Markdown(f\"Interactive Phase 2 map saved to `{phase2_map['html_path']}`\"))\n"
            "display(IFrame(src=phase2_map['html_path'].as_uri(), width='100%', height=780))"
        ),
        nbf.v4.new_markdown_cell(
            "## Artefact Paths and Timing\n\n"
            "The final inspection cell shows the file locations that were written by the Phase 2 run together with the notebook stage timing log.\n\n"
            "This is useful when you want to:\n\n"
            "- open the persisted graph tables directly from disk\n"
            "- compare multiple graph snapshots\n"
            "- hand the produced artefacts to the next phase without rerunning the notebook"
        ),
        nbf.v4.new_code_cell(
            "show_paths(phase2_result['paths'])\n"
            "display(pd.DataFrame(PIPELINE_STAGE_LOG))"
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    path = build_notebook()
    print(path)
