"""Merge historical intake/recovery manifests into one worker ZIP audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
OUT_ROOT = DATA_ROOT / "_manifests" / "intake_recovery_worker_zip_audit"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def clean_worker_id(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    completeness = DATA_ROOT / "simulation_jobs" / "empirical_hf_completeness_audit_20260605"
    upload = DATA_ROOT / "simulation_jobs" / "empirical_missing_hf_source_upload_20260605"
    final = DATA_ROOT / "_manifests" / "hf_inventory_final"

    planned = read_csv(completeness / "planned_workers_vs_hf.csv")
    completion = read_csv(completeness / "worker_completion_status_vs_hf.csv")
    recovery = read_csv(completeness / "missing_planned_workers_local_recovery_status.csv")
    upload_manifest = read_csv(upload / "upload_manifest.csv")
    read_csv(upload / "upload_manifest_ready.csv")
    zip_validation = read_csv(upload / "zip_validation.csv")
    expected_vs_hf = read_csv(final / "expected_vs_hf_final.csv")
    read_csv(final / "missing_source_zips_final.csv")
    read_csv(final / "deferred_source_missing.csv")
    read_csv(final / "available_hf_roots_for_ac_opf_all48.csv")

    base = expected_vs_hf.copy()
    if base.empty:
        raise SystemExit("No expected_vs_hf_final.csv found; cannot build audit.")
    if "worker_id" not in base.columns:
        raise SystemExit("expected_vs_hf_final.csv does not contain worker_id.")
    base["worker_id"] = base["worker_id"].map(clean_worker_id)

    def merge_unique(left: pd.DataFrame, right: pd.DataFrame, cols: list[str], suffix: str) -> pd.DataFrame:
        if right.empty or "worker_id" not in right.columns:
            return left
        rhs = right.copy()
        rhs["worker_id"] = rhs["worker_id"].map(clean_worker_id)
        keep = ["worker_id"] + [c for c in cols if c in rhs.columns]
        rhs = rhs[keep].drop_duplicates("worker_id")
        return left.merge(rhs, on="worker_id", how="left", suffixes=("", suffix))

    base = merge_unique(
        base,
        planned,
        ["plan", "pool", "expected_batches", "expected_scenarios", "snapshot_id", "exists_on_hf_by_worker_id"],
        "_planned",
    )
    base = merge_unique(
        base,
        completion,
        [
            "assumed_complete_from_hf_pdf_green",
            "batch_count",
            "batch_size_areas",
            "expected_batch_indices_json",
            "local_completed_batch_indices_json",
            "local_opf_complete_batch_indices_json",
            "missing_batch_count",
            "missing_batch_indices_json",
            "pdf_status",
            "zip_size_bytes",
        ],
        "_completion",
    )
    base = merge_unique(
        base,
        recovery,
        [
            "local_extracted_root_count",
            "local_label_rows_total",
            "local_zip_candidate_count",
            "local_zip_candidates",
            "recoverable_from_extracted",
        ],
        "_recovery",
    )
    base = merge_unique(
        base,
        upload_manifest,
        [
            "status",
            "local_root_count",
            "file_count_added",
            "zip_path",
            "zip_size_bytes",
            "zip_size_mb",
            "hf_target_path",
            "note",
        ],
        "_upload",
    )
    base = merge_unique(
        base,
        zip_validation,
        [c for c in zip_validation.columns if c != "worker_id"],
        "_validation",
    )

    # Normalize key booleans/status fields.
    if "availability_status" not in base.columns:
        if "exists_on_hf" in base.columns:
            base["availability_status"] = base["exists_on_hf"].map(lambda x: "available" if bool(x) else "missing")
        else:
            base["availability_status"] = ""
    base["is_available_for_ac_opf"] = base["availability_status"].astype(str).str.lower().eq("available")
    base["is_deferred_missing"] = base["availability_status"].astype(str).str.lower().eq("deferred_source_missing")
    if "status" in base.columns:
        base["recovery_upload_status"] = base["status"]
    else:
        base["recovery_upload_status"] = ""

    # Expected scenarios from planned audit are 700 per original worker, while
    # recovery entries may represent partial rebuilt ZIPs. Keep both columns.
    for col in ["expected_scenarios", "local_label_rows_total", "local_root_count", "local_extracted_root_count"]:
        if col in base.columns:
            base[col] = pd.to_numeric(base[col], errors="coerce")

    # Clear action field for humans.
    def action(row: pd.Series) -> str:
        if bool(row.get("is_available_for_ac_opf", False)):
            return "use_for_opf_workers"
        status = str(row.get("recovery_upload_status", "")).lower()
        if "not_recoverable" in status or bool(row.get("is_deferred_missing", False)):
            return "locate_original_kaggle_output_or_rerun_worker"
        if "rebuilt" in status:
            return "verify_upload_or_hf_path_alias"
        return "inspect_manifest"

    base["recommended_action"] = base.apply(action, axis=1)

    cols_first = [
        "worker_id",
        "availability_status",
        "recommended_action",
        "source_zip_name",
        "source_zip_hf_path",
        "expected_source_zip_hf_path",
        "reason_if_deferred",
        "scenario_family",
        "batch",
        "expected_root_snapshot_id",
        "expected_scenarios",
        "pdf_status",
        "missing_batch_count",
        "missing_batch_indices_json",
        "local_extracted_root_count",
        "local_label_rows_total",
        "recoverable_from_extracted",
        "recovery_upload_status",
        "local_root_count",
        "file_count_added",
        "zip_path",
        "hf_target_path",
        "source_tables",
    ]
    ordered = [c for c in cols_first if c in base.columns] + [c for c in base.columns if c not in cols_first]
    base = base[ordered]

    missing = base[~base["is_available_for_ac_opf"]].copy()
    available = base[base["is_available_for_ac_opf"]].copy()

    base.to_csv(OUT_ROOT / "intake_recovery_worker_zip_audit.csv", index=False)
    missing.to_csv(OUT_ROOT / "missing_or_deferred_worker_zips.csv", index=False)
    available.to_csv(OUT_ROOT / "available_worker_zips_for_ac_opf.csv", index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows_total_expected_refs": int(len(base)),
        "available_for_ac_opf": int(len(available)),
        "missing_or_deferred": int(len(missing)),
        "missing_worker_ids": missing["worker_id"].dropna().astype(str).tolist(),
        "available_expected_scenarios_sum": float(pd.to_numeric(available.get("expected_scenarios", 0), errors="coerce").fillna(0).sum())
        if "expected_scenarios" in available.columns
        else None,
        "missing_expected_scenarios_sum": float(pd.to_numeric(missing.get("expected_scenarios", 0), errors="coerce").fillna(0).sum())
        if "expected_scenarios" in missing.columns
        else None,
        "input_manifests": {
            "planned_workers_vs_hf": str(completeness / "planned_workers_vs_hf.csv"),
            "worker_completion_status_vs_hf": str(completeness / "worker_completion_status_vs_hf.csv"),
            "missing_planned_workers_local_recovery_status": str(
                completeness / "missing_planned_workers_local_recovery_status.csv"
            ),
            "upload_manifest": str(upload / "upload_manifest.csv"),
            "zip_validation": str(upload / "zip_validation.csv"),
            "expected_vs_hf_final": str(final / "expected_vs_hf_final.csv"),
            "missing_source_zips_final": str(final / "missing_source_zips_final.csv"),
            "deferred_source_missing": str(final / "deferred_source_missing.csv"),
            "available_hf_roots_for_ac_opf_all48": str(final / "available_hf_roots_for_ac_opf_all48.csv"),
        },
    }
    (OUT_ROOT / "intake_recovery_worker_zip_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Intake Recovery Worker ZIP Audit",
        "",
        f"Generated: `{summary['generated_at_utc']}`",
        "",
        f"- Expected source references: `{summary['rows_total_expected_refs']}`",
        f"- Available for AC OPF: `{summary['available_for_ac_opf']}`",
        f"- Missing/deferred: `{summary['missing_or_deferred']}`",
        "",
        "## Missing / Deferred Worker IDs",
        "",
        ", ".join(f"`{x}`" for x in summary["missing_worker_ids"]) or "None",
        "",
        "## Files",
        "",
        "- `intake_recovery_worker_zip_audit.csv`: full merged audit.",
        "- `missing_or_deferred_worker_zips.csv`: worker/ZIPs to locate or rerun.",
        "- `available_worker_zips_for_ac_opf.csv`: source ZIPs currently usable by AC OPF workers.",
    ]
    (OUT_ROOT / "intake_recovery_worker_zip_audit.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
