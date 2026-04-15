"""Audit local and Hugging Face PF/OPF data warehouse inventory.

The report focuses on all48 V3 empirical balanced source data, local extracted
scenario/PF roots, and current OPF AC-EV worker coverage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def classify_local_manifest(path: Path) -> str:
    text = path.as_posix().lower()
    if "/hf_downloads/v3_physical_empirical_balanced_v2_all48_full4395/extracted/" in text:
        return "local_hf_empirical_balanced_extracted"
    if "/_canary/" in text or "/surrogate_outputs/" in text:
        return "local_generated_canary_or_training_output"
    if "/manual_downloads/" in text:
        return "local_manual_download_source_or_extract"
    if "/v3/" in text:
        return "local_other_v3"
    if "/v2/" in text:
        return "local_v2"
    return "local_other"


def snapshot_from_manifest(path: Path) -> str:
    for part in path.parts:
        if part.startswith("snapshot="):
            return part.split("=", 1)[1]
    return path.parent.name


def required_pf_files(manifest_path: Path) -> dict[str, bool]:
    snapshot = snapshot_from_manifest(manifest_path)
    root = manifest_path.parent
    # Scenario manifests live under scenario_factory/snapshot=...; sibling PF
    # labels usually live under solver/snapshot=...
    solver_root = None
    topology_root = None
    parts = list(root.parts)
    if "scenario_factory" in parts:
        idx = parts.index("scenario_factory")
        impl_root = Path(*parts[:idx])
        solver_root = impl_root / "solver" / f"snapshot={snapshot}"
        topology_candidates = [
            impl_root / "topology" / f"snapshot={snapshot}",
            impl_root / "topology" / "phase3_9" / f"snapshot={snapshot}",
        ]
        topology_root = next((candidate for candidate in topology_candidates if candidate.exists()), topology_candidates[0])
    return {
        "labels": bool(solver_root and (solver_root / "labels.parquet").exists()),
        "pf_node_labels": bool(solver_root and (solver_root / "pf_node_labels.parquet").exists()),
        "pf_edge_labels": bool(solver_root and (solver_root / "pf_edge_labels.parquet").exists()),
        "injection_timeseries": bool(root and (root / "injection_timeseries.parquet").exists()),
        "electrical_nodes": bool(topology_root and (topology_root / "electrical_nodes.parquet").exists()),
        "electrical_edges": bool(topology_root and (topology_root / "electrical_edges.parquet").exists()),
    }


def audit_local_manifests() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    manifests = sorted(DATA_ROOT.rglob("scenario_manifest.parquet"))
    for path in manifests:
        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            rows.append(
                {
                    "manifest_path": safe_rel(path),
                    "dataset_group": classify_local_manifest(path),
                    "snapshot_id": snapshot_from_manifest(path),
                    "read_error": repr(exc),
                    "scenario_rows": 0,
                    "area_count": 0,
                    "scenario_family_count": 0,
                    "estimated_all48_scenarios": 0,
                }
            )
            continue
        scenario_rows = int(len(df))
        area_count = int(df["secondary_area_id"].nunique()) if "secondary_area_id" in df.columns else 0
        family_count = int(df["scenario_family"].nunique()) if "scenario_family" in df.columns else 0
        rows_per_area = {}
        if "secondary_area_id" in df.columns:
            vc = df.groupby("secondary_area_id").size()
            rows_per_area = {
                "min_scenarios_per_area": int(vc.min()) if len(vc) else 0,
                "max_scenarios_per_area": int(vc.max()) if len(vc) else 0,
                "mean_scenarios_per_area": float(vc.mean()) if len(vc) else 0.0,
            }
        files = required_pf_files(path)
        rows.append(
            {
                "manifest_path": safe_rel(path),
                "dataset_group": classify_local_manifest(path),
                "snapshot_id": snapshot_from_manifest(path),
                "read_error": "",
                "scenario_rows": scenario_rows,
                "area_count": area_count,
                "scenario_family_count": family_count,
                "estimated_all48_scenarios": scenario_rows,
                "pf_ready": all(files.values()),
                **rows_per_area,
                **{f"has_{key}": value for key, value in files.items()},
            }
        )
    return pd.DataFrame(rows)


def find_worker_plans() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(PROJECT_ROOT.rglob("*.csv")):
        name = path.name.lower()
        text = path.as_posix().lower()
        if not (
            "worker_plan" in name
            or "/configs/" in text
            or "available_hf_roots" in name
            or "expected_source_zips" in name
            or "hf_inventory" in name
        ):
            continue
        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        cols = set(df.columns)
        if cols & {"worker_id", "source_zip_paths", "source_zip_hf_path", "max_scenarios", "area_count"}:
            rows.append(
                {
                    "csv_path": safe_rel(path),
                    "columns": "|".join(map(str, df.columns)),
                    "sample_rows": int(len(df)),
                    "file_size_bytes": int(path.stat().st_size),
                }
            )
    return pd.DataFrame(rows)


def audit_opf_plan() -> tuple[pd.DataFrame, dict[str, Any]]:
    candidates = [
        PROJECT_ROOT / "kaggle_opf_ac_ev_label_workers_fixed" / "configs" / "opf_ac_ev_worker_plan.csv",
        PROJECT_ROOT
        / "kaggle_opf_ac_ev_label_workers_fixed"
        / "kaggle_opf_ac_ev_label_workers_fixed"
        / "configs"
        / "opf_ac_ev_worker_plan.csv",
    ]
    plan_path = next((path for path in candidates if path.exists()), None)
    if plan_path is None:
        return pd.DataFrame(), {"plan_found": False}
    plan = pd.read_csv(plan_path)
    source_zip_series = plan.get("source_zip_paths", pd.Series(dtype=str)).fillna("").astype(str)
    source_zips = source_zip_series.str.split("|").explode()
    source_zips = source_zips[source_zips.astype(str).str.len() > 0]
    max_scenarios = pd.to_numeric(plan.get("max_scenarios", 0), errors="coerce").fillna(0).astype(int)
    summary = {
        "plan_found": True,
        "plan_path": safe_rel(plan_path),
        "worker_count": int(len(plan)),
        "total_worker_scenario_budget": int(max_scenarios.sum()),
        "unique_source_zip_paths_assigned": int(source_zips.nunique()),
        "source_zip_assignment_rows": int(len(source_zips)),
        "scenario_budget_per_worker_min": int(max_scenarios.min()) if len(max_scenarios) else 0,
        "scenario_budget_per_worker_max": int(max_scenarios.max()) if len(max_scenarios) else 0,
    }
    return plan, summary


def list_hf_inventory() -> pd.DataFrame:
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return pd.DataFrame([{"path": "", "error": f"huggingface_hub import failed: {exc!r}"}])
    api = HfApi()
    rows: list[dict[str, Any]] = []
    try:
        for item in api.list_repo_tree(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            path_in_repo=HF_PREFIX,
            recursive=True,
        ):
            path = getattr(item, "path", "")
            size = getattr(item, "size", None)
            rows.append(
                {
                    "path": str(path).replace("\\", "/"),
                    "size_bytes": int(size or 0),
                    "is_zip": str(path).lower().endswith(".zip"),
                    "is_source_zip": str(path).lower().endswith(".zip")
                    and "/opf_ac_ev_labels" not in str(path).lower()
                    and "/opf_shift" not in str(path).lower(),
                    "is_opf_ac_ev_output": str(path).lower().endswith(".zip")
                    and "/opf_ac_ev_labels" in str(path).lower(),
                }
            )
    except Exception as exc:
        rows.append({"path": "", "error": repr(exc), "size_bytes": 0, "is_zip": False})
    return pd.DataFrame(rows)


def summarize(local: pd.DataFrame, hf: pd.DataFrame, opf_plan_summary: dict[str, Any]) -> dict[str, Any]:
    by_group: dict[str, Any] = {}
    if not local.empty:
        grouped = local.groupby("dataset_group", dropna=False)
        for group, df in grouped:
            by_group[str(group)] = {
                "manifest_count": int(len(df)),
                "pf_ready_manifest_count": int(df.get("pf_ready", pd.Series(dtype=bool)).fillna(False).sum()),
                "scenario_rows": int(pd.to_numeric(df["scenario_rows"], errors="coerce").fillna(0).sum()),
                "area_rows_sum": int(pd.to_numeric(df["area_count"], errors="coerce").fillna(0).sum()),
                "unique_snapshot_count": int(df["snapshot_id"].nunique()) if "snapshot_id" in df.columns else 0,
            }
    hf_summary = {}
    if not hf.empty and "error" not in hf.columns:
        hf_source = hf.loc[hf["is_source_zip"]].copy()
        hf_source["zip_name"] = hf_source["path"].astype(str).str.rsplit("/", n=1).str[-1]
        hf_summary = {
            "hf_file_count_under_prefix": int(len(hf)),
            "hf_zip_count_under_prefix": int(hf["is_zip"].sum()),
            "hf_source_zip_count": int(hf["is_source_zip"].sum()),
            "hf_unique_source_zip_name_count": int(hf_source["zip_name"].nunique()) if not hf_source.empty else 0,
            "hf_duplicate_source_zip_path_count": int(len(hf_source) - hf_source["zip_name"].nunique())
            if not hf_source.empty
            else 0,
            "hf_opf_ac_ev_output_zip_count": int(hf["is_opf_ac_ev_output"].sum()),
            "hf_source_zip_total_gb": round(float(hf.loc[hf["is_source_zip"], "size_bytes"].sum()) / (1024**3), 3),
            "hf_opf_ac_ev_output_zip_total_mb": round(
                float(hf.loc[hf["is_opf_ac_ev_output"], "size_bytes"].sum()) / (1024**2), 3
            ),
        }
    else:
        hf_summary = {"hf_error": hf.to_dict(orient="records") if not hf.empty else "empty"}

    empirical = by_group.get("local_hf_empirical_balanced_extracted", {})
    empirical_scenarios = int(empirical.get("scenario_rows", 0))
    worker_budget = int(opf_plan_summary.get("total_worker_scenario_budget", 0) or 0)
    return {
        "generated_at_utc": now_utc(),
        "local_by_group": by_group,
        "hugging_face": hf_summary,
        "opf_worker_plan": opf_plan_summary,
        "coverage_math": {
            "empirical_local_all48_scenarios": empirical_scenarios,
            "opf_one_wave_scenario_budget": worker_budget,
            "opf_one_wave_percent_of_local_empirical": round(worker_budget / empirical_scenarios * 100, 3)
            if empirical_scenarios
            else 0.0,
            "area_equivalent_at_14_scenarios_per_area": round(worker_budget / 14, 2) if worker_budget else 0.0,
        },
    }


def main() -> int:
    out_dir = DATA_ROOT / "_manifests" / f"data_warehouse_inventory_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    local = audit_local_manifests()
    worker_csvs = find_worker_plans()
    opf_plan, opf_plan_summary = audit_opf_plan()
    hf = list_hf_inventory()
    summary = summarize(local, hf, opf_plan_summary)

    local.to_csv(out_dir / "local_scenario_manifest_inventory.csv", index=False)
    worker_csvs.to_csv(out_dir / "local_worker_and_manifest_csv_inventory.csv", index=False)
    opf_plan.to_csv(out_dir / "current_opf_ac_ev_worker_plan.csv", index=False)
    hf.to_csv(out_dir / "hf_inventory_under_empirical_prefix.csv", index=False)
    (out_dir / "data_warehouse_inventory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Data Warehouse Inventory Summary",
        "",
        f"Generated: `{summary['generated_at_utc']}`",
        "",
        "## Key Numbers",
        "",
        f"- Local empirical extracted all48 scenarios: `{summary['coverage_math']['empirical_local_all48_scenarios']}`",
        f"- Current OPF one-wave scenario budget: `{summary['coverage_math']['opf_one_wave_scenario_budget']}`",
        f"- One-wave coverage of local empirical: `{summary['coverage_math']['opf_one_wave_percent_of_local_empirical']}%`",
        f"- One-wave area equivalent at 14 scenarios/area: `{summary['coverage_math']['area_equivalent_at_14_scenarios_per_area']}`",
        "",
        "## Local Groups",
        "",
    ]
    for group, values in summary["local_by_group"].items():
        md.append(f"- `{group}`: {values}")
    md.extend(["", "## Hugging Face", "", f"```json\n{json.dumps(summary['hugging_face'], indent=2)}\n```"])
    (out_dir / "data_warehouse_inventory_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), **summary["coverage_math"], "hf": summary["hugging_face"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
