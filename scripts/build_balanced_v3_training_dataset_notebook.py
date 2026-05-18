from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "38_Balanced_V3_Training_Dataset_Builder.ipynb"
BUILD_REPORT_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "notebook38_balanced_dataset_build_report.json"


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "project": {
            "name": "Balanced V3 training dataset builder",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    cells = []
    cells.append(
        md(
            """
            # Notebook 38 - Balanced V3 Training Dataset Builder

            This notebook creates the dataset contract used by Notebook 30
            (static PF/OPF graph surrogate) and Notebook 36 (temporal 48-step
            PF/OPF surrogate).

            The goal is strict balance before training:

            - Static graph rows are balanced by canonical `primary_subclass`.
            - Temporal sequences are balanced by the worst subclass reached
              across the 48-step sequence.
            - V3 empirical balanced all48 is the primary source.
            - Older V3 all48 is used only as a balancing add-on when a subclass
              is missing or underrepresented.
            - `INFEASIBLE` is kept in a classification-only manifest, but it is
              excluded from voltage/loading regression manifests because there
              is no solved PF target.

            Perfect balance here means equal row counts for every requested
            non-infeasible subclass in the training manifest. If a subclass
            does not exist in the available data, the notebook writes an
            evidence report instead of pretending the dataset is perfect.
            """
        )
    )
    cells.append(
        md(
            """
            ## 1. Configuration Knobs

            Use this cell as the control panel.

            Common settings:

            - `RUN_MODE = "full"` builds the real training manifests.
            - `RUN_MODE = "smoke"` limits roots and rows to test the plumbing.
            - `MAX_ROWS_PER_BUCKET = None` means downsample each subclass to
              the smallest available subclass count.
            - `MAX_SEQUENCES_PER_BUCKET = None` does the same for temporal
              sequences.
            - `REQUIRE_ALL_BUCKETS = True` marks the build as failed if any of
              the nine solved subclasses are missing.

            Notebook 30 and Notebook 36 will look for
            `latest_balanced_training_dataset.json` under
            `data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3`.
            """
        )
    )
    cells.append(
        code(
            r'''
            from __future__ import annotations

            import json
            import sys
            from pathlib import Path

            import pandas as pd

            PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            DATASET_NAME = "v3_empirical_balanced_plus_older_v3"
            RUN_MODE = "full"  # smoke | full
            RANDOM_SEED = 20260531
            EXPECTED_STEPS = 48

            PRIMARY_INCLUDE_PATTERN = r"empirical_balanced|empirical_balanced_v2_all48|all48_full4395|balanced_all48"
            OLDER_V3_INCLUDE_PATTERN = (
                r"v3b_all48|all48_b50|remaining3446_v3b_all48|eligible4395_v3b_all48|"
                r"remaining510_v3b_all48|pf_surrogate_v3_physical"
            )
            EXCLUDE_PATTERN = r"sampled6|critical|canary|smoke|integration20"

            REQUIRE_ALL_BUCKETS = True
            INCLUDE_INFEASIBLE_CLASSIFICATION_MANIFEST = True

            if RUN_MODE == "smoke":
                MAX_PRIMARY_ROOTS = 2
                MAX_OLDER_ROOTS = 2
                MAX_ROWS_PER_BUCKET = 5
                MAX_SEQUENCES_PER_BUCKET = 3
                MIN_STATIC_BUCKET_ROWS = 1
                MIN_TEMPORAL_BUCKET_SEQUENCES = 1
            else:
                MAX_PRIMARY_ROOTS = None
                MAX_OLDER_ROOTS = None
                MAX_ROWS_PER_BUCKET = None
                MAX_SEQUENCES_PER_BUCKET = None
                MIN_STATIC_BUCKET_ROWS = 100
                MIN_TEMPORAL_BUCKET_SEQUENCES = 100

            OUTPUT_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "training_datasets" / DATASET_NAME
            print("Project root:", PROJECT_ROOT)
            print("Dataset output root:", OUTPUT_ROOT)
            print("Run mode:", RUN_MODE)
            print("Primary source pattern:", PRIMARY_INCLUDE_PATTERN)
            print("Older V3 balancing pattern:", OLDER_V3_INCLUDE_PATTERN)
            print("Max rows per subclass:", MAX_ROWS_PER_BUCKET)
            print("Max sequences per subclass:", MAX_SEQUENCES_PER_BUCKET)
            print("Minimum static rows required per subclass:", MIN_STATIC_BUCKET_ROWS)
            print("Minimum temporal sequences required per subclass:", MIN_TEMPORAL_BUCKET_SEQUENCES)
            '''
        )
    )
    cells.append(
        md(
            """
            ## 2. Build Balanced Manifests

            This cell discovers eligible V3 all48 roots, stamps canonical class
            policy fields, cleans regression-eligible solved PF rows, then
            selects an equal number of rows per subclass.

            The output is not a copied dataset. It is a manifest and allowlist
            pointing to existing roots. That keeps disk usage low and avoids
            duplicating the 18+ GB empirical lake.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.balanced_dataset import (
                BalancedDatasetConfig,
                build_balanced_training_dataset,
            )

            config = BalancedDatasetConfig(
                project_root=PROJECT_ROOT,
                dataset_name=DATASET_NAME,
                random_seed=RANDOM_SEED,
                expected_steps=EXPECTED_STEPS,
                primary_include_pattern=PRIMARY_INCLUDE_PATTERN,
                older_v3_include_pattern=OLDER_V3_INCLUDE_PATTERN,
                exclude_pattern=EXCLUDE_PATTERN,
                max_primary_roots=MAX_PRIMARY_ROOTS,
                max_older_roots=MAX_OLDER_ROOTS,
                max_rows_per_bucket=MAX_ROWS_PER_BUCKET,
                max_sequences_per_bucket=MAX_SEQUENCES_PER_BUCKET,
                min_static_bucket_rows=MIN_STATIC_BUCKET_ROWS,
                min_temporal_bucket_sequences=MIN_TEMPORAL_BUCKET_SEQUENCES,
                include_infeasible_classification_manifest=INCLUDE_INFEASIBLE_CLASSIFICATION_MANIFEST,
                require_all_static_buckets=REQUIRE_ALL_BUCKETS,
                require_all_temporal_buckets=REQUIRE_ALL_BUCKETS,
                notes={"run_mode": RUN_MODE, "purpose": "default dataset contract for notebooks 30 and 36"},
            )

            report = build_balanced_training_dataset(config)
            print(json.dumps({
                "dataset_root": report["dataset_root"],
                "perfect_balance_gate_passed": report["perfect_balance_gate_passed"],
                "static_perfectly_balanced": report["static_perfectly_balanced"],
                "temporal_perfectly_balanced": report["temporal_perfectly_balanced"],
                "static_rows": report["static_rows"],
                "temporal_sequences": report["temporal_sequences"],
                "static_missing_buckets": report["static_missing_buckets"],
                "temporal_missing_buckets": report["temporal_missing_buckets"],
                "static_low_support_buckets": report["static_low_support_buckets"],
                "temporal_low_support_buckets": report["temporal_low_support_buckets"],
                "static_excluded_from_training_buckets": report["static_excluded_from_training_buckets"],
                "temporal_excluded_from_training_buckets": report["temporal_excluded_from_training_buckets"],
                "next_action": report["next_action"],
            }, indent=2, default=str))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 3. Inspect Distribution

            The tables below are the evidence Notebook 30 and Notebook 36 will
            depend on. Counts should be equal across the nine solved subclasses.
            If they are not equal, the report explains which subclass is
            missing and what must be generated next.
            """
        )
    )
    cells.append(
        code(
            r'''
            dataset_root = Path(report["dataset_root"])
            static_dist = pd.read_parquet(dataset_root / "static_subclass_distribution.parquet")
            temporal_dist = pd.read_parquet(dataset_root / "temporal_subclass_distribution.parquet")
            source_mix = pd.read_parquet(dataset_root / "source_mix.parquet")
            pointer = json.loads((OUTPUT_ROOT / "latest_balanced_training_dataset.json").read_text(encoding="utf-8"))

            print("Pointer:", json.dumps(pointer, indent=2, default=str))
            print("Static subclass distribution")
            display(static_dist)
            print("Temporal subclass distribution")
            display(temporal_dist)
            print("Source mix")
            display(source_mix)
            '''
        )
    )
    cells.append(
        md(
            """
            ## 4. Notebook 30 / 36 Contract Check

            These are the files the training notebooks consume:

            - `balanced_static_graph_manifest.parquet` for Notebook 30.
            - `balanced_static_graph_allowlist.csv` for Notebook 30's graph
              cache builder.
            - `balanced_temporal_sequence_manifest.parquet` for Notebook 36.
            - `latest_balanced_training_dataset.json` as the stable pointer.
            """
        )
    )
    cells.append(
        code(
            r'''
            required = [
                Path(pointer["balanced_static_graph_manifest"]),
                Path(pointer["balanced_static_graph_allowlist"]),
                Path(pointer["balanced_temporal_sequence_manifest"]),
                Path(pointer["candidate_root_index"]),
                Path(pointer["report_json"]),
                Path(pointer["report_md"]),
            ]
            missing = [str(path) for path in required if not path.exists() or path.stat().st_size <= 0]
            if missing:
                raise FileNotFoundError("Missing balanced dataset artifacts: " + json.dumps(missing, indent=2))

            static_manifest = pd.read_parquet(pointer["balanced_static_graph_manifest"])
            temporal_manifest = pd.read_parquet(pointer["balanced_temporal_sequence_manifest"])
            print("Static rows:", len(static_manifest), "roots:", static_manifest["source_root"].nunique())
            print("Temporal sequences:", len(temporal_manifest), "roots:", temporal_manifest["root_path"].nunique() if not temporal_manifest.empty else 0)
            print("Ready for Notebook 30:", pointer["accepted_for_notebook30"] if "accepted_for_notebook30" in pointer else len(static_manifest) > 0)
            print("Ready for Notebook 36:", pointer["accepted_for_notebook36"] if "accepted_for_notebook36" in pointer else len(temporal_manifest) > 0)
            '''
        )
    )
    nb["cells"] = cells
    return nb


def main() -> int:
    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    BUILD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUILD_REPORT_PATH.write_text(
        json.dumps(
            {
                "notebook_path": str(NOTEBOOK_PATH),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "cell_count": len(nb["cells"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
