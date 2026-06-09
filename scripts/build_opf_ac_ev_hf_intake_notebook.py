from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "45A_OPF_AC_EV_HF_Label_Intake_And_Dataset_Builder.ipynb"
BUILD_REPORT_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "notebook45a_opf_ac_ev_hf_intake_build_report.json"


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
            "name": "OPF AC-EV label intake and dataset builder",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    cells = []
    cells.append(
        md(
            """
            # Notebook 45A - OPF AC-EV HF Label Intake And Dataset Builder

            This notebook is the only Hugging Face intake stage for the final
            OPF AC-EV surrogate. It downloads **only** ZIP overlays under:

            `AIsekai/lv-twin-checkpoints/pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395/opf_ac_ev_labels_v1`

            It does not download V3 scenario source ZIPs, PF label source ZIPs,
            topology source ZIPs, or old `opf_shift` / `opf_proxy` data. Its
            output is a prepared training dataset that Notebook 45 consumes.
            """
        )
    )
    cells.append(
        md(
            """
            ## 0. Configuration

            Full mode is the default because this intake notebook is meant to
            prepare the OPF training lake. Smoke mode downloads at most two OPF
            overlay ZIPs; canary mode uses around 40. The dedupe policy avoids
            downloading both combined worker ZIPs and their split ZIP duplicates.

            `HF_TOKEN` is resolved at runtime from the environment or Kaggle Secrets and is never printed.
            """
        )
    )
    cells.append(
        code(
            r'''
            from __future__ import annotations

            import os
            import sys
            from datetime import datetime, timezone
            from pathlib import Path

            def _resolve_project_root() -> Path:
                configured = os.environ.get("GEAS_PROJECT_ROOT", "").strip()
                if configured:
                    return Path(configured).expanduser().resolve()
                cwd = Path.cwd().resolve()
                for candidate in (cwd, *cwd.parents):
                    if (candidate / "implementation_root").exists():
                        return candidate
                return cwd

            PROJECT_ROOT = _resolve_project_root()
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            RUN_MODE = "full"  # "smoke" | "canary" | "full"
            DOWNLOAD_FROM_HF = True
            FORCE_REDOWNLOAD = False
            FORCE_REEXTRACT = False
            ALLOW_LOCAL_CANARY_FALLBACK = True
            DEDUPE_POLICY = "prefer_worker_combined"  # "prefer_worker_combined" | "prefer_worker_split" | "none"

            HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
            HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395/opf_ac_ev_labels_v1"
            def _resolve_hf_token() -> str:
                token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
                if token:
                    return token
                try:
                    from kaggle_secrets import UserSecretsClient
                    return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
                except Exception:
                    return ""

            HF_TOKEN = _resolve_hf_token()

            MAX_HF_ZIPS_BY_MODE = {"smoke": 2, "canary": 40, "full": None}
            RUN_STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

            DOWNLOAD_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "hf_downloads" / "v3_physical_empirical_balanced_v2_all48_full4395" / "opf_ac_ev_labels_v1"
            EXTRACT_ROOT = DOWNLOAD_ROOT / "_extracted"
            DATASET_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "training_datasets" / "opf_ac_ev_surrogate" / f"{RUN_MODE}_{RUN_STAMP}"
            DATASET_POINTER_PATH = PROJECT_ROOT / "data" / "digital_twin_outputs" / "training_datasets" / "opf_ac_ev_surrogate" / "latest_opf_ac_ev_dataset_pointer.json"

            LOCAL_OPF_CANARY_FALLBACKS = [
                PROJECT_ROOT / "data" / "digital_twin_outputs" / "_canary" / "opf_ac_ev_socp_trafo_guard_filtered_100",
                PROJECT_ROOT / "data" / "digital_twin_outputs" / "_canary" / "opf_ac_ev_fixed_worker_smoke_20260612T014927",
            ]

            if "opf_ac_ev_labels_v1" not in HF_PATH_PREFIX:
                raise ValueError("HF_PATH_PREFIX must point to the OPF AC-EV overlay prefix only.")
            forbidden = ["v3_physical_eligible4395_v3b_all48_wave176", "scenario", "pf_labels", "opf_shift", "opf_proxy"]
            if any(token in HF_PATH_PREFIX.lower() for token in forbidden):
                raise ValueError(f"Refusing non-OPF-label Hugging Face prefix: {HF_PATH_PREFIX}")

            print("RUN_MODE:", RUN_MODE)
            print("DEDUPE_POLICY:", DEDUPE_POLICY)
            print("HF_REPO_ID:", HF_REPO_ID)
            print("OPF-only HF prefix:", HF_PATH_PREFIX)
            print("DATASET_ROOT:", DATASET_ROOT)
            print("HF token configured:", bool(HF_TOKEN))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 1. Environment Check
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            import json

            modules = ["pandas", "numpy", "sklearn", "huggingface_hub", "pyarrow", "matplotlib"]
            env_report = {}
            for name in modules:
                try:
                    mod = importlib.import_module(name)
                    env_report[name] = getattr(mod, "__version__", "imported")
                except Exception as exc:
                    env_report[name] = f"missing: {type(exc).__name__}: {exc}"

            DATASET_ROOT.mkdir(parents=True, exist_ok=True)
            (DATASET_ROOT / "env_report.json").write_text(json.dumps(env_report, indent=2), encoding="utf-8")
            env_report
            '''
        )
    )
    cells.append(
        md(
            """
            ## 2. OPF-Only HF Inventory, Download, And Extract

            This cell lists remote files first and filters strictly to ZIP files
            under `opf_ac_ev_labels_v1`.
            """
        )
    )
    cells.append(
        code(
            r'''
            import pandas as pd
            from implementation_root.surrogate.opf_ac_ev.data import (
                list_hf_opf_ac_ev_zips,
                deduplicate_hf_opf_ac_ev_inventory,
                zip_role_from_name,
                download_hf_zips,
                extract_zip_overlays,
            )

            hf_inventory_raw = list_hf_opf_ac_ev_zips(HF_REPO_ID, HF_PATH_PREFIX, token=HF_TOKEN or None)
            if hf_inventory_raw.empty:
                raise FileNotFoundError(f"No OPF AC-EV ZIP overlays found under {HF_REPO_ID}/{HF_PATH_PREFIX}")
            if not hf_inventory_raw["hf_path"].str.contains("/opf_ac_ev_labels_v1/").all():
                bad = hf_inventory_raw.loc[~hf_inventory_raw["hf_path"].str.contains("/opf_ac_ev_labels_v1/"), "hf_path"].head().tolist()
                raise ValueError(f"Inventory included non-OPF-overlay paths: {bad}")

            hf_inventory = deduplicate_hf_opf_ac_ev_inventory(hf_inventory_raw, policy=DEDUPE_POLICY)
            hf_inventory_raw.to_csv(DATASET_ROOT / "hf_opf_ac_ev_inventory_raw.csv", index=False)
            hf_inventory.to_csv(DATASET_ROOT / "hf_opf_ac_ev_inventory.csv", index=False)
            dedupe_report = {
                "remote_opf_zip_count_raw": int(len(hf_inventory_raw)),
                "remote_worker_count_raw": int(hf_inventory_raw["worker_id"].nunique()),
                "remote_opf_zip_count_selected": int(len(hf_inventory)),
                "remote_worker_count_selected": int(hf_inventory["worker_id"].nunique()),
                "dedupe_policy": DEDUPE_POLICY,
                "zip_role_distribution_raw": hf_inventory_raw.assign(
                    zip_role=[
                        zip_role_from_name(row.zip_name, row.worker_id)
                        for row in hf_inventory_raw.itertuples()
                    ]
                )["zip_role"].value_counts().to_dict(),
                "zip_role_distribution_selected": hf_inventory["zip_role"].value_counts().to_dict() if "zip_role" in hf_inventory else {},
            }
            (DATASET_ROOT / "hf_opf_ac_ev_dedupe_report.json").write_text(json.dumps(dedupe_report, indent=2), encoding="utf-8")
            print("Remote OPF AC-EV ZIPs raw:", len(hf_inventory_raw))
            print("Remote OPF AC-EV ZIPs selected after dedupe:", len(hf_inventory))
            display(hf_inventory.head())

            max_zips = MAX_HF_ZIPS_BY_MODE[RUN_MODE]
            download_manifest = pd.DataFrame()
            extracted_manifest = pd.DataFrame()
            if DOWNLOAD_FROM_HF:
                download_manifest = download_hf_zips(
                    hf_inventory,
                    DOWNLOAD_ROOT / "zips",
                    token=HF_TOKEN or None,
                    max_files=max_zips,
                    force_download=FORCE_REDOWNLOAD,
                )
                if not download_manifest["hf_path"].str.contains("/opf_ac_ev_labels_v1/").all():
                    raise ValueError("Download manifest contains a non-OPF-overlay path.")
                download_manifest.to_csv(DATASET_ROOT / "hf_download_manifest.csv", index=False)

                extracted_manifest = extract_zip_overlays(
                    download_manifest,
                    EXTRACT_ROOT,
                    force=FORCE_REEXTRACT,
                )
                extracted_manifest.to_csv(DATASET_ROOT / "hf_extract_manifest.csv", index=False)
                print("Downloaded/extracted OPF overlay ZIPs:", len(extracted_manifest))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 3. Aggregate OPF Contract Tables

            This stage discovers nested `opf_ac_ev` folders inside the overlay
            ZIPs and aggregates only the final OPF AC-EV contract parquets.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.opf_ac_ev.data import (
                discover_opf_ac_ev_dirs,
                aggregate_opf_ac_ev_labels,
                build_learning_tables_from_aggregated_root,
            )

            search_roots = []
            if not extracted_manifest.empty:
                search_roots.extend(extracted_manifest["extract_dir"].astype(str).tolist())

            opf_dirs = discover_opf_ac_ev_dirs(search_roots)
            if opf_dirs.empty and ALLOW_LOCAL_CANARY_FALLBACK:
                print("No downloaded OPF dirs found; falling back to local OPF AC-EV canary directories.")
                opf_dirs = discover_opf_ac_ev_dirs(LOCAL_OPF_CANARY_FALLBACKS)

            if opf_dirs.empty:
                raise FileNotFoundError("No OPF AC-EV contract directories found.")

            opf_dirs.to_csv(DATASET_ROOT / "opf_ac_ev_contract_dirs.csv", index=False)
            print("OPF contract dirs:", len(opf_dirs))
            display(opf_dirs.head())

            tables, aggregate_manifest, aggregate_report = aggregate_opf_ac_ev_labels(
                opf_dirs,
                DATASET_ROOT / "aggregated",
                return_tables=False,
                batch_size_dirs=8,
            )
            print(json.dumps(aggregate_report, indent=2, default=str)[:4000])

            scenario_table, terminal_table, cleaning_report = build_learning_tables_from_aggregated_root(
                DATASET_ROOT / "aggregated",
                DATASET_ROOT,
                terminal_batch_size=50_000,
                terminal_preview_rows=1_000,
            )
            cleaning_report = {"aggregation": aggregate_report, "cleaning": cleaning_report}
            (DATASET_ROOT / "cleaning_report.json").write_text(json.dumps(cleaning_report, indent=2, default=str), encoding="utf-8")

            print("Scenario table:", scenario_table.shape)
            print("Terminal preview:", terminal_table.shape)
            print(json.dumps(cleaning_report, indent=2, default=str))
            display(scenario_table.head())
            display(terminal_table.head())
            '''
        )
    )
    cells.append(
        md(
            """
            ## 4. EDA And Data Quality
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.opf_ac_ev.eda import build_eda_report

            eda_tables = {"opf_ac_schedule_labels": scenario_table}
            eda_report = build_eda_report(eda_tables, scenario_table, terminal_table, DATASET_ROOT / "eda")
            print(json.dumps(eda_report, indent=2, default=str)[:5000])
            '''
        )
    )
    cells.append(
        md(
            """
            ## 5. Write Latest Dataset Pointer

            Notebook 45 reads this pointer by default. If you want Notebook 45
            to use another prepared dataset, override `OPF_DATASET_ROOT` there.
            """
        )
    )
    cells.append(
        code(
            r'''
            pointer = {
                "dataset_root": str(DATASET_ROOT),
                "aggregated_root": str(DATASET_ROOT / "aggregated"),
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_mode": RUN_MODE,
                "hf_repo_id": HF_REPO_ID,
                "hf_path_prefix": HF_PATH_PREFIX,
                "remote_opf_zip_count_raw": int(len(hf_inventory_raw)),
                "remote_opf_zip_count_selected": int(len(hf_inventory)),
                "dedupe_policy": DEDUPE_POLICY,
                "downloaded_zip_count": int(len(download_manifest)) if "download_manifest" in globals() else 0,
                "opf_contract_dir_count": int(len(opf_dirs)),
                "scenario_rows": int(len(scenario_table)),
                "terminal_rows": int(cleaning_report.get("cleaning", {}).get("terminal_input_rows", len(terminal_table))),
                "terminal_preview_rows": int(len(terminal_table)),
                "artifact": "opf_ac_ev_surrogate_training_dataset",
            }
            DATASET_POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
            DATASET_POINTER_PATH.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
            (DATASET_ROOT / "dataset_pointer.json").write_text(json.dumps(pointer, indent=2), encoding="utf-8")
            pointer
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
                "cell_count": len(nb["cells"]),
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
