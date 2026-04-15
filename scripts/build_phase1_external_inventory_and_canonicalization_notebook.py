from __future__ import annotations

from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "17_Phase1_External_Inventory_and_Canonicalization.ipynb"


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
            "# Phase 1 External Inventory and Lossless Canonicalization\n\n"
            "This notebook is the end-to-end execution surface for the rebuilt Phase 1 described in `latex/main.tex`.\n\n"
            "It runs two tightly linked stages:\n"
            "1. **Phase 0 inventory** over the external numbered folders under the authoritative raw root.\n"
            "2. **Phase 1 lossless canonicalization** into the new `implementation_root/`.\n\n"
            "The notebook is intentionally verbose. Every execution cell is preceded by a markdown cell that explains exactly why the cell exists, what it reads, what it writes, what assumptions it makes, and how its output feeds the next step.\n\n"
            "## Scope boundary\n\n"
            "This notebook does **not** run the old repo-local `raw/` acquisition pipeline. It runs the rebuilt external-root architecture directly against the numbered folders in:\n\n"
            "`legacy_grid_ev_advisory/data`\n\n"
            "By default it includes the core source families `1`, `2`, `3`, and `5`. The optional ACN source family `4` can be turned on if needed."
        ),
        nbf.v4.new_markdown_cell(
            "## Bootstrap\n\n"
            "This cell makes the notebook self-contained.\n\n"
            "It resolves the repo root even if the notebook is launched from the `notebooks/` directory, injects the repo into `sys.path`, imports the actual production orchestration modules, and configures pandas display settings so that the inspection cells later in the notebook remain readable.\n\n"
            "Nothing is executed against data yet. This cell only prepares the Python environment."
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
            "from src.orchestration.phase0 import run_phase0_inventory\n"
            "from src.orchestration.phase1_rebuild import run_phase1_rebuild\n"
            "\n"
            "pd.set_option('display.max_columns', 200)\n"
            "pd.set_option('display.width', 220)\n"
            "print('REPO_ROOT =', REPO_ROOT)"
        ),
        nbf.v4.new_markdown_cell(
            "## Configuration\n\n"
            "This is the only cell you should edit before running the notebook end to end.\n\n"
            "The configuration object below makes the execution contract explicit:\n\n"
            "- the authoritative external raw root\n"
            "- the numbered folders to include\n"
            "- whether the optional ACN folder should be scanned\n"
            "- whether Phase 0 should recompute checksums\n"
            "- whether Phase 0 should be rerun before Phase 1 canonicalization\n\n"
            "Keeping all runtime choices in one place makes the notebook reproducible and easy to audit."
        ),
        nbf.v4.new_code_cell(
            "CONFIG = {\n"
            "    'external_raw_root': Path(os.environ.get('GEAS_LEGACY_DATA_ROOT', str(Path.cwd() / 'data'))),\n"
            "    'selected_source_folders': [\n"
            "        '1- OptimizePrime',\n"
            "        '2- SimBench',\n"
            "        '3- UKPN',\n"
            "        '5-Dundee',\n"
            "    ],\n"
            "    'include_optional_acn': False,\n"
            "    'compute_checksums': True,\n"
            "    'rerun_phase0_before_phase1': True,\n"
            "    'preview_rows': 10,\n"
            "}\n"
            "CONFIG"
        ),
        nbf.v4.new_markdown_cell(
            "## Helper Utilities\n\n"
            "This cell defines small notebook-only helpers.\n\n"
            "`fresh_config()` resets the config singleton so the notebook can override the external raw root safely.\n\n"
            "`run_stage()` wraps each major phase in timing and status reporting.\n\n"
            "`show_paths()` renders path artifacts into a compact table so you can immediately see what was written and where.\n\n"
            "These helpers are deliberately lightweight; the actual pipeline logic still lives in the production modules."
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
            "## Phase 0 Execution\n\n"
            "This cell runs the rebuilt external inventory directly against the authoritative raw root.\n\n"
            "Conceptually, this is the custody and lineage step. It does **not** move files into the repo. Instead it scans the numbered source folders in place, builds the registry artifacts under `implementation_root/registry/`, and records the logical-family and schema fingerprints that Phase 1 canonicalization will consume.\n\n"
            "If `compute_checksums` is enabled, the inventory also materializes the SHA256 registry so that duplicate detection and snapshot reproducibility are anchored to actual file content."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase0_result = run_stage(\n"
            "    'Phase 0 external numbered-folder inventory',\n"
            "    lambda: run_phase0_inventory(\n"
            "        config,\n"
            "        selected_source_folders=CONFIG['selected_source_folders'],\n"
            "        include_optional=CONFIG['include_optional_acn'],\n"
            "        compute_checksums_enabled=CONFIG['compute_checksums'],\n"
            "    ),\n"
            ")\n"
            "PIPELINE_RESULTS['phase0'] = phase0_result\n"
            "phase0_result"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 0 Inspection\n\n"
            "The next cell reads the registry outputs produced by Phase 0 and surfaces them in notebook-friendly previews.\n\n"
            "This inspection matters for two reasons:\n\n"
            "1. It lets you confirm that the external raw root and numbered-folder scoping behaved as expected.\n"
            "2. It shows the exact logical families that the canonicalization step will convert next.\n\n"
            "The previews intentionally focus on the raw manifest and the logical-family registry because those are the most important trust surfaces at this stage.\n\n"
            "Pay particular attention to `schema_status` values in the schema registry:\n\n"
            "- `fingerprinted` means Phase 0 successfully extracted schema metadata for that concrete file.\n"
            "- `family_variant_unreadable` means that one raw representation was malformed or unreadable, but another file in the same logical family fingerprinted successfully, so the family remains covered without hiding the corrupted variant.\n"
            "- `unsupported_format` means the file was inventoried but not treated as a schema-bearing table-like artefact."
        ),
        nbf.v4.new_code_cell(
            "phase0_raw_manifest = pd.read_csv(phase0_result['paths']['raw_manifest_csv'])\n"
            "phase0_schema_registry = pd.read_csv(phase0_result['paths']['schema_registry_csv'])\n"
            "phase0_logical_families = pd.read_csv(phase0_result['paths']['logical_family_registry_csv'])\n"
            "phase0_summary = json.loads(Path(phase0_result['paths']['inventory_summary_json']).read_text(encoding='utf-8'))\n"
            "display(pd.DataFrame([phase0_summary]))\n"
            "display(phase0_raw_manifest.head(CONFIG['preview_rows']))\n"
            "display(phase0_schema_registry['schema_status'].value_counts(dropna=False).rename_axis('schema_status').reset_index(name='count'))\n"
            "display(phase0_schema_registry[phase0_schema_registry['schema_status'] != 'fingerprinted'].head(CONFIG['preview_rows']))\n"
            "display(phase0_logical_families.head(CONFIG['preview_rows']))\n"
            "show_paths(phase0_result['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 1 Execution\n\n"
            "This cell runs the rebuilt Phase 1 canonicalization pipeline.\n\n"
            "The implementation is intentionally **lossless-first**. It reads the latest Phase 0 registry snapshot, loads every schema-enabled file in the selected source families, and writes lineage-preserving Parquet datasets under `implementation_root/canonical/`.\n\n"
            "Each canonical row gets explicit lineage columns linking it back to:\n\n"
            "- the raw file id\n"
            "- the source system and source folder\n"
            "- the logical family id\n"
            "- the raw path\n"
            "- the subtable or worksheet name where applicable\n"
            "- the raw row number and a row hash\n\n"
            "This makes the canonical layer auditable without forcing a second copy-oriented raw-lake design."
        ),
        nbf.v4.new_code_cell(
            "config = fresh_config()\n"
            "phase1_result = run_stage(\n"
            "    'Phase 1 lossless canonicalization',\n"
            "    lambda: run_phase1_rebuild(\n"
            "        config,\n"
            "        selected_source_folders=CONFIG['selected_source_folders'],\n"
            "        include_optional=CONFIG['include_optional_acn'],\n"
            "        compute_checksums_enabled=CONFIG['compute_checksums'],\n"
            "        rerun_phase0=CONFIG['rerun_phase0_before_phase1'],\n"
            "    ),\n"
            ")\n"
            "PIPELINE_RESULTS['phase1'] = phase1_result\n"
            "phase1_result"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 1 Inspection\n\n"
            "This cell surfaces the key Phase 1 outputs:\n\n"
            "- the run summary\n"
            "- the canonical table registry\n"
            "- the quality report\n"
            "- the generated documentation artifacts\n\n"
            "The goal is to make it easy to answer three questions immediately after the run:\n\n"
            "1. Which logical families were successfully canonicalized?\n"
            "2. How many rows were written by source family?\n"
            "3. Did any raw files fail the expected-row-count checks?"
        ),
        nbf.v4.new_code_cell(
            "phase1_summary = json.loads(Path(phase1_result['phase1']['paths']['phase1_canonical_summary_json']).read_text(encoding='utf-8'))\n"
            "phase1_table_registry = pd.read_csv(phase1_result['phase1']['paths']['canonical_table_registry_csv'])\n"
            "phase1_quality = pd.read_csv(phase1_result['phase1']['paths']['canonical_quality_report_csv'])\n"
            "display(pd.DataFrame([phase1_summary]))\n"
            "display(phase1_table_registry.head(CONFIG['preview_rows']))\n"
            "display(phase1_quality.head(CONFIG['preview_rows']))\n"
            "show_paths(phase1_result['phase1']['paths'])"
        ),
        nbf.v4.new_markdown_cell(
            "## Sample Canonical Dataset Preview\n\n"
            "The final inspection cell opens one concrete canonical dataset from the table registry and previews the first rows.\n\n"
            "This is the fastest practical way to verify that the canonical layer contains both:\n\n"
            "- the original source columns\n"
            "- the new lineage columns prefixed with `dt_`\n\n"
            "The preview confirms that the phase wrote real end-user tables rather than only summaries and registries."
        ),
        nbf.v4.new_code_cell(
            "sample_table = phase1_table_registry.iloc[0]\n"
            "sample_path = Path(sample_table['table_path'])\n"
            "sample_part = sorted(sample_path.glob('*.parquet'))[0]\n"
            "sample_frame = pd.read_parquet(sample_part)\n"
            "display(Markdown(f\"**Sample logical family:** `{sample_table['logical_family_id']}`\"))\n"
            "display(Markdown(f\"**Sample parquet part:** `{sample_part}`\"))\n"
            "display(sample_frame.head(CONFIG['preview_rows']))\n"
            "display(pd.DataFrame(PIPELINE_STAGE_LOG))"
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    path = build_notebook()
    print(path)
