from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "19_Phase3_Bridge_and_Regional_Completion.ipynb"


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
            "# Phase 3 Bridge and Regional SimBench Completion\n\n"
            "This notebook is the end-to-end execution surface for the rebuilt graph-first Phase 3 implementation defined in `latex/main.tex`.\n\n"
            "Phase 3 consumes the Phase 2 UKPN observed graph and produces explicit bridge artefacts. It does not hide cross-system assumptions as fake foreign keys. Instead, it writes candidate tables, final bridge tables, override tables, review queues, regional SimBench completion decisions, and completed-node placement tables.\n\n"
            "The notebook is intentionally verbose. Each code cell is preceded by Markdown that explains what the cell reads, what it writes, why it exists, and how its output should be interpreted."
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 Architecture\n\n"
            "The main architecture correction is that Phase 3 is **region-first**, not isolated-depot-first. Depots and public EV stations were already anchored to the observed UKPN graph in Phase 2. Phase 3 now works from those graph regions into SimBench completion.\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            "    A[Phase 2 UKPN graph] --> B[Depot-to-UKPN final bridges]\n"
            "    A --> C[Public station-to-UKPN final bridges]\n"
            "    A --> D[Unresolved UKPN regions]\n"
            "    E[Canonical SimBench mixed-all pool] --> F[Candidate library]\n"
            "    D --> G[Region feature extraction]\n"
            "    F --> H[Top-k region-to-SimBench scoring]\n"
            "    G --> H\n"
            "    H --> I[Final regional completion decisions]\n"
            "    I --> J[Completed region references]\n"
            "    B --> K[Joint asset node placement]\n"
            "    C --> K\n"
            "    I --> K\n"
            "    K --> L[Phase 4-ready bridge artefacts]\n"
            "```\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell prepares the runtime. It resolves the repository root, adds it to `sys.path`, imports the production Phase 3 orchestration functions, and configures pandas display options.\n\n"
            "No bridge logic happens in this cell. It is deliberately boring setup, because the notebook should run the production implementation rather than duplicating business logic in notebook-only cells."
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
            "from src.orchestration.phase3 import load_phase3_summary, run_phase3\n"
            "from src.visualization.notebook_maps import build_phase3_bridge_map\n"
            "\n"
            "pd.set_option('display.max_columns', 240)\n"
            "pd.set_option('display.width', 260)\n"
            "print('REPO_ROOT =', REPO_ROOT)"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "This cell centralizes runtime choices. The defaults mean: read the latest Phase 2 graph snapshot, read the canonical snapshot referenced by that graph metadata, use the current working-truth depot mapping, and create a new Phase 3 bridge snapshot.\n\n"
            "The external raw root is still listed because the global config object expects it, but Phase 3 does **not** read raw files. Phase 3 consumes Phase 1 and Phase 2 outputs only."
        ),
        nbf.v4.new_code_cell(
            "CONFIG = {\n"
            "    'external_raw_root': Path(os.environ.get('GEAS_LEGACY_DATA_ROOT', str(Path.cwd() / 'data'))),\n"
            "    'implementation_root': Path(os.environ.get('GEAS_IMPLEMENTATION_ROOT', str(Path.cwd() / 'implementation_root'))),\n"
            "    'graph_snapshot_id': '',\n"
            "    'canonical_snapshot_id': '',\n"
            "    'bridge_snapshot_id': '',\n"
            "    'depot_mapping_path': Path(os.environ.get('GEAS_DEPOT_MAPPING_PATH', str(Path.cwd() / 'bridge' / 'depot_to_ukpn_final_v2.csv'))),\n"
            "    'preview_rows': 10,\n"
            "    'map_max_public_stations': 5000,\n"
            "}\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Notebook Helpers\n\n"
            "This cell defines notebook-only helpers.\n\n"
            "`fresh_config()` resets the singleton config and applies the external raw root setting. `run_stage()` wraps the real production call with simple timing output. `show_paths()` converts path dictionaries into a readable dataframe so every written artefact can be inspected."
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
            "## Inspect Phase 2 Input Metadata\n\n"
            "Phase 3 must never guess which graph it is extending. This cell reads the latest Phase 2 graph metadata and shows the exact graph and canonical snapshots that will feed bridge construction.\n\n"
            "If you want to reproduce an older run, set `CONFIG['graph_snapshot_id']` and `CONFIG['canonical_snapshot_id']` explicitly before running the notebook."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "latest_graph_path = config.implementation_root / 'graph' / 'ukpn' / 'latest_snapshot.json'\n"
            "latest_graph_meta = json.loads(latest_graph_path.read_text(encoding='utf-8'))\n"
            "resolved_graph_snapshot_id = CONFIG['graph_snapshot_id'] or latest_graph_meta['graph_snapshot_id']\n"
            "resolved_canonical_snapshot_id = CONFIG['canonical_snapshot_id'] or latest_graph_meta['canonical_snapshot_id']\n"
            "display(pd.DataFrame([latest_graph_meta]))\n"
            "print('Resolved graph snapshot id =', resolved_graph_snapshot_id)\n"
            "print('Resolved canonical snapshot id =', resolved_canonical_snapshot_id)"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 Execution\n\n"
            "This is the main execution cell. It calls the production `run_phase3()` orchestration function, which delegates to the rebuilt graph-first bridge implementation.\n\n"
            "The runner performs these steps:\n\n"
            "1. Load Phase 2 graph tables: nodes, edges, unresolved regions, and region membership.\n"
            "2. Load the current 9-depot working-truth mapping as explicit baseline v1.\n"
            "3. Load canonical SimBench mixed-all families and build a candidate library.\n"
            "4. Create depot-to-UKPN candidate, final, override, and review tables.\n"
            "5. Create public-station-to-UKPN candidate, final, override, and review tables.\n"
            "6. Score top-k UKPN-region-to-SimBench candidates for every unresolved region.\n"
            "7. Select final regional completion decisions with reuse and composition logic.\n"
            "8. Place depot and public station assets jointly into the completed regional graph references.\n"
            "9. Write QA, summary, and data dictionary artefacts."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase3_result = run_stage(\n"
            "    'Phase 3 bridge and regional SimBench completion',\n"
            "    lambda: run_phase3(\n"
            "        config,\n"
            "        graph_snapshot_id=CONFIG['graph_snapshot_id'] or None,\n"
            "        canonical_snapshot_id=CONFIG['canonical_snapshot_id'] or None,\n"
            "        bridge_snapshot_id=CONFIG['bridge_snapshot_id'] or None,\n"
            "        depot_mapping_path=CONFIG['depot_mapping_path'],\n"
            "    ),\n"
            ")\n"
            "PIPELINE_RESULTS['phase3'] = phase3_result\n"
            "phase3_result"
        ),
        nbf.v4.new_markdown_cell(
            "## Summary and QA Gate\n\n"
            "This cell loads the notebook-friendly Phase 3 summary. The QA report is the quickest answer to: did Phase 3 produce all required bridge surfaces at the expected scale?\n\n"
            "The current gate checks depot coverage, public station coverage, region completion coverage, top-k candidate coverage, placement coverage, tiny-feeder prevention, and working-truth override explicitness."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase3_summary = load_phase3_summary(config, bridge_snapshot_id=phase3_result['bridge_snapshot_id'])\n"
            "display(pd.DataFrame([phase3_summary['summary']]))\n"
            "display(phase3_summary['phase3_bridge_qa_report'])\n"
            "show_paths(phase3_summary['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Load Phase 3 Artefacts\n\n"
            "This cell opens the main Phase 3 CSV artefacts. CSV is used for notebook inspection; Parquet siblings are written for efficient downstream execution.\n\n"
            "The loaded frames are intentionally named after their contract role: final bridge tables, candidate tables, review queues, region features, SimBench library, and placements."
        ),
        nbf.v4.new_code_cell(
            "bridge_root = phase3_summary['paths']['bridge_root']\n"
            "depot_final = pd.read_csv(bridge_root / 'depot_to_ukpn_final.csv')\n"
            "depot_candidates = pd.read_csv(bridge_root / 'depot_to_ukpn_candidates.csv')\n"
            "public_final = pd.read_csv(bridge_root / 'public_station_to_ukpn_final.csv')\n"
            "region_features = pd.read_csv(bridge_root / 'ukpn_region_features.csv')\n"
            "simbench_library = pd.read_csv(bridge_root / 'simbench_candidate_library.csv')\n"
            "region_candidates = pd.read_csv(bridge_root / 'ukpn_region_to_simbench_candidates.csv')\n"
            "region_final = pd.read_csv(bridge_root / 'ukpn_region_to_simbench_final.csv')\n"
            "placements = pd.read_csv(bridge_root / 'asset_node_placements.csv')\n"
            "placement_candidates = pd.read_csv(bridge_root / 'asset_node_placement_candidates.csv')\n"
            "\n"
            "for name, frame in {\n"
            "    'depot_final': depot_final,\n"
            "    'depot_candidates': depot_candidates,\n"
            "    'public_final': public_final,\n"
            "    'region_features': region_features,\n"
            "    'simbench_library': simbench_library,\n"
            "    'region_candidates': region_candidates,\n"
            "    'region_final': region_final,\n"
            "    'placements': placements,\n"
            "    'placement_candidates': placement_candidates,\n"
            "}.items():\n"
            "    print(f'{name}: {frame.shape}')"
        ),
        nbf.v4.new_markdown_cell(
            "## Depot-to-UKPN Bridge Inspection\n\n"
            "This section inspects Phase 3A for the 9 current depots.\n\n"
            "The final table uses the working-truth baseline v1. The candidate table keeps nearby alternatives and score components so the baseline is reviewable rather than a hidden constant. The override table records provenance, author, rationale, date, and supersession policy."
        ),
        nbf.v4.new_code_cell(
            "display(depot_final.head(CONFIG['preview_rows']))\n"
            "display(depot_candidates.sort_values(['depot_id', 'candidate_rank']).head(30))\n"
            "display(pd.read_csv(bridge_root / 'depot_to_ukpn_overrides.csv'))\n"
            "display(pd.read_csv(bridge_root / 'depot_to_ukpn_review_queue.csv'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Public Station-to-UKPN Bridge Inspection\n\n"
            "This section inspects the public EV station bridge surface.\n\n"
            "The station inventory is observed asset truth, not observed load truth. Phase 3 carries forward the Phase 2 spatial/contextual attachment and estimates public EV pressure for later scenario generation. Any low-confidence or missing-context attachment is routed to a review queue rather than hidden."
        ),
        nbf.v4.new_code_cell(
            "display(public_final.head(CONFIG['preview_rows']))\n"
            "display(public_final[['confidence', 'estimated_public_ev_kw']].describe())\n"
            "display(pd.read_csv(bridge_root / 'public_station_to_ukpn_review_queue.csv').head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## SimBench Candidate Library\n\n"
            "This cell inspects the SimBench candidate library. Each candidate is a root SimBench network or subnetwork extracted from the canonical mixed-all pool.\n\n"
            "The library stores features needed for region-first completion: node count, line count, transformer count, transformer capacity, connected load, voltage class, load-class proxy, and topology richness."
        ),
        nbf.v4.new_code_cell(
            "display(simbench_library.head(CONFIG['preview_rows']))\n"
            "display(simbench_library.groupby('simbench_voltage_class').agg(\n"
            "    candidate_count=('simbench_network_id', 'nunique'),\n"
            "    median_capacity_kva=('candidate_capacity_kva', 'median'),\n"
            "    median_nodes=('simbench_node_count', 'median'),\n"
            ").reset_index())"
        ),
        nbf.v4.new_markdown_cell(
            "## UKPN Region-to-SimBench Completion\n\n"
            "This section inspects Phase 3C.\n\n"
            "For every unresolved UKPN region, the runner stores top-k SimBench candidates and then selects a final completion decision. Large regions may use a virtual multi-network composition rather than pretending one undersized feeder is enough."
        ),
        nbf.v4.new_code_cell(
            "display(region_features.head(CONFIG['preview_rows']))\n"
            "display(region_candidates.sort_values(['ukpn_region_id', 'candidate_rank']).head(25))\n"
            "display(region_final.head(CONFIG['preview_rows']))\n"
            "display(region_final['completion_mode'].value_counts().rename_axis('completion_mode').reset_index(name='count'))\n"
            "display(pd.read_csv(bridge_root / 'ukpn_region_to_simbench_review_queue.csv'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Completed Region References\n\n"
            "The completed graph is represented as virtual references instead of physically copying SimBench nodes and edges thousands of times.\n\n"
            "This is a deliberate storage design: Phase 4 can instantiate the selected SimBench template when a solver case is built. Phase 3 records the completion decision and composition slots without exploding disk usage."
        ),
        nbf.v4.new_code_cell(
            "completed_refs = pd.read_csv(bridge_root / 'completed_region_references.csv')\n"
            "display(completed_refs.head(CONFIG['preview_rows']))\n"
            "display(completed_refs.groupby('completion_mode').size().rename('reference_count').reset_index())"
        ),
        nbf.v4.new_markdown_cell(
            "## Joint Asset Node Placement\n\n"
            "This section inspects Phase 3D.\n\n"
            "Depot and public EV station loads are placed only after the asset has a UKPN region and that region has a SimBench completion. Placement modes are explicit: single node, split node, multi-node composition, or unplaced review. This prevents hidden UI-side or solver-side remapping later."
        ),
        nbf.v4.new_code_cell(
            "display(placements.head(CONFIG['preview_rows']))\n"
            "display(placements['placement_mode'].value_counts().rename_axis('placement_mode').reset_index(name='count'))\n"
            "display(placements.groupby('asset_type').agg(\n"
            "    placement_rows=('placement_id', 'count'),\n"
            "    unique_assets=('asset_node_id', 'nunique'),\n"
            "    assigned_kw=('assigned_kw', 'sum'),\n"
            ").reset_index())\n"
            "display(pd.read_csv(bridge_root / 'asset_node_placement_review_queue.csv').head(CONFIG['preview_rows']))"
        ),
        nbf.v4.new_markdown_cell(
            "## Interactive Phase 3 Bridge and Completion Map\n\n"
            "This cell builds a standalone interactive HTML map from the Phase 3 bridge/completion outputs and embeds it in the notebook.\n\n"
            "It is a notebook-side visual explorer, not the production dashboard. It reads the Phase 3 bridge snapshot plus the Phase 2 node coordinates and shows the relationships that matter most before Phase 4:\n\n"
            "- completed UKPN regions, colored by SimBench completion mode and sized by required capacity\n"
            "- depot bridges, including the working-truth baseline depots and their UKPN bridge lines\n"
            "- a deterministic sample of public station bridges\n"
            "- review-needed public station bridges, where present\n\n"
            "The goal is to let you visually sanity-check the bridge alphabet: UKPN region, asset anchors, SimBench completion decision, confidence, and review status. The saved HTML file lives under `implementation_root/visualizations/` and does not interfere with any existing dashboard code."
        ),
        nbf.v4.new_code_cell(
            "graph_snapshot_for_map = phase3_summary['summary'].get('graph_snapshot_id') or resolved_graph_snapshot_id\n"
            "graph_root_for_map = CONFIG['implementation_root'] / 'graph' / 'ukpn' / f'snapshot={graph_snapshot_for_map}'\n"
            "phase2_nodes_for_map = pd.read_parquet(graph_root_for_map / 'nodes.parquet')\n"
            "\n"
            "phase3_map_output = CONFIG['implementation_root'] / 'visualizations' / f\"phase3_bridge_completion_{phase3_result['bridge_snapshot_id']}.html\"\n"
            "phase3_map = build_phase3_bridge_map(\n"
            "    nodes=phase2_nodes_for_map,\n"
            "    depot_final=depot_final,\n"
            "    public_final=public_final,\n"
            "    region_features=region_features,\n"
            "    region_final=region_final,\n"
            "    output_path=phase3_map_output,\n"
            "    max_public_stations=CONFIG['map_max_public_stations'],\n"
            ")\n"
            "display(pd.DataFrame([{'layer': key, 'mapped_rows': value} for key, value in phase3_map['layer_counts'].items()]))\n"
            "display(Markdown(f\"Interactive Phase 3 map saved to `{phase3_map['html_path']}`\"))\n"
            "display(IFrame(src=phase3_map['html_path'].as_uri(), width='100%', height=780))"
        ),
        nbf.v4.new_markdown_cell(
            "## Artefact Contract Check\n\n"
            "This final check makes the notebook fail loudly if the main Phase 3 contract is broken.\n\n"
            "The assertions here are intentionally high level. Detailed row-by-row validation belongs in tests and QA reports. The notebook gate confirms that the required families exist and that the status is acceptable before Phase 4 uses these outputs."
        ),
        nbf.v4.new_code_cell(
            "qa = phase3_summary['phase3_bridge_qa_report']\n"
            "assert phase3_summary['summary']['overall_status'] in {'pass', 'pass_with_review'}\n"
            "assert qa['status'].isin(['pass']).all(), qa\n"
            "assert len(depot_final) == 9\n"
            "assert len(public_final) > 0\n"
            "assert len(region_final) == len(region_features)\n"
            "assert placements['asset_node_id'].nunique() == len(depot_final) + len(public_final)\n"
            "display(Markdown('**Phase 3 notebook gate passed. The bridge/completion snapshot is ready for Phase 4 scenario and injection work.**'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Next Step\n\n"
            "The next implementation phase is Phase 4: scenario and solver preparation.\n\n"
            "Phase 4 should consume the Phase 3 bridge snapshot and build a 30-minute injection surface. It should combine baseline non-EV demand, depot background load, depot EV charging, public EV ambient pressure, flexibility controls, and repair logic into solver-ready nodal injections."
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    print(build_notebook())
