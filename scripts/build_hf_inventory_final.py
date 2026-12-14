"""Build final Hugging Face source ZIP inventory for all48 AC OPF labeling.

The script lists Hugging Face repository files through the Hub API only. It
does not download source ZIP payloads. Expected source references are merged
from the existing OPF worker audit, empirical completeness audit, and recovered
source upload manifests.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ID = "AIsekai/lv-twin-checkpoints"
REPO_TYPE = "dataset"
HF_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "digital_twin_outputs" / "_manifests" / "hf_inventory_final"

SOURCE_FILES = {
    "opf_shift_present": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "opf_shift_hf_source_audit_20260605"
    / "present_source_zips.csv",
    "opf_shift_missing": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "opf_shift_hf_source_audit_20260605"
    / "missing_source_zips.csv",
    "upload_manifest": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_missing_hf_source_upload_20260605"
    / "upload_manifest.csv",
    "upload_manifest_ready": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_missing_hf_source_upload_20260605"
    / "upload_manifest_ready.csv",
    "planned_workers": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_hf_completeness_audit_20260605"
    / "planned_workers_vs_hf.csv",
    "worker_completion": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_hf_completeness_audit_20260605"
    / "worker_completion_status_vs_hf.csv",
    "local_recovery": PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_hf_completeness_audit_20260605"
    / "missing_planned_workers_local_recovery_status.csv",
}


ZIP_RE = re.compile(
    r"distributed_output_pf_surrogate_v3_physical_empirical_balanced_v2_all48_full4395_(?:recovery_)?(?P<worker>eb48(?:on|off|rec)\d+)\.zip$"
)


@dataclass(frozen=True)
class ExpectedRef:
    worker_id: str
    source_zip_name: str
    source_zip_hf_path: str
    expected_root_snapshot_id: str
    scenario_family: str
    batch: str
    source_tables: str
    expected_status_hint: str = ""
    reason_if_deferred_hint: str = ""


def _read_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text.replace("\\", "/").strip("/")


def _infer_worker_from_zip(zip_name: str) -> str:
    match = ZIP_RE.search(zip_name)
    return match.group("worker") if match else ""


def _infer_zip_name(worker_id: str, recovery: bool = False) -> str:
    if recovery or worker_id.startswith("eb48rec"):
        return f"distributed_output_pf_surrogate_v3_physical_empirical_balanced_v2_all48_full4395_recovery_{worker_id}.zip"
    return f"distributed_output_pf_surrogate_v3_physical_empirical_balanced_v2_all48_full4395_{worker_id}.zip"


def _infer_hf_path(worker_id: str, zip_name: str) -> str:
    worker_id = _clean(worker_id) or _infer_worker_from_zip(zip_name)
    return f"{HF_PREFIX}/{worker_id}/{zip_name}".replace("\\", "/")


def _infer_snapshot(worker_id: str) -> str:
    return f"pf_surrogate_v3_physical_empirical_balanced_v2_all48_full4395_{worker_id}"


def _scenario_family(worker_id: str, zip_name: str) -> str:
    if "recovery_" in zip_name or worker_id.startswith("eb48rec"):
        return "empirical_balanced_recovery_all48"
    if worker_id.startswith("eb48on"):
        return "empirical_balanced_online_all48"
    if worker_id.startswith("eb48off"):
        return "empirical_balanced_offline_all48"
    return "empirical_balanced_all48"


def _batch(worker_id: str) -> str:
    match = re.search(r"(\d+)$", worker_id)
    return match.group(1) if match else ""


def _add_ref(refs: dict[tuple[str, str, str], dict[str, Any]], ref: ExpectedRef) -> None:
    key = (ref.worker_id, ref.source_zip_name, ref.source_zip_hf_path)
    if key in refs:
        old = refs[key]
        tables = set(filter(None, str(old.get("source_tables", "")).split("|")))
        tables.update(filter(None, ref.source_tables.split("|")))
        old["source_tables"] = "|".join(sorted(tables))
        if ref.expected_status_hint and not old.get("expected_status_hint"):
            old["expected_status_hint"] = ref.expected_status_hint
        if ref.reason_if_deferred_hint and not old.get("reason_if_deferred_hint"):
            old["reason_if_deferred_hint"] = ref.reason_if_deferred_hint
        return
    refs[key] = ref.__dict__.copy()


def _expected_from_sources() -> pd.DataFrame:
    refs: dict[tuple[str, str, str], dict[str, Any]] = {}

    present = _read_csv(SOURCE_FILES["opf_shift_present"])
    for row in present.to_dict(orient="records"):
        worker = _clean(row.get("source_worker_id")) or _infer_worker_from_zip(_clean(row.get("source_zip_name")))
        zip_name = _clean(row.get("source_zip_name")) or _infer_zip_name(worker)
        hf_path = _clean(row.get("source_zip_path")) or _infer_hf_path(worker, zip_name)
        if worker and zip_name and hf_path:
            _add_ref(
                refs,
                ExpectedRef(
                    worker_id=worker,
                    source_zip_name=zip_name,
                    source_zip_hf_path=hf_path,
                    expected_root_snapshot_id=_infer_snapshot(worker),
                    scenario_family=_scenario_family(worker, zip_name),
                    batch=_batch(worker),
                    source_tables="opf_shift_present",
                    expected_status_hint="previously_present_for_opf_shift",
                ),
            )

    missing = _read_csv(SOURCE_FILES["opf_shift_missing"])
    for row in missing.to_dict(orient="records"):
        worker = _clean(row.get("source_worker_id")) or _clean(row.get("worker_id"))
        zip_name = _clean(row.get("source_zip_name")) or _infer_zip_name(worker)
        hf_path = _clean(row.get("source_zip_path")) or _infer_hf_path(worker, zip_name)
        if worker and zip_name and hf_path:
            _add_ref(
                refs,
                ExpectedRef(
                    worker_id=worker,
                    source_zip_name=zip_name,
                    source_zip_hf_path=hf_path,
                    expected_root_snapshot_id=_infer_snapshot(worker),
                    scenario_family=_scenario_family(worker, zip_name),
                    batch=_batch(worker),
                    source_tables="opf_shift_missing",
                    expected_status_hint="previously_missing_for_opf_shift",
                ),
            )

    for table_name in ("upload_manifest", "upload_manifest_ready"):
        upload = _read_csv(SOURCE_FILES[table_name])
        for row in upload.to_dict(orient="records"):
            worker = _clean(row.get("worker_id"))
            zip_name = _clean(row.get("zip_name")) or _infer_zip_name(worker)
            hf_path = _clean(row.get("hf_target_path")) or _infer_hf_path(worker, zip_name)
            status = _clean(row.get("status"))
            if worker and zip_name and hf_path:
                reason = "not recoverable locally during 2026-06-05 recovery audit" if status == "not_recoverable" else ""
                _add_ref(
                    refs,
                    ExpectedRef(
                        worker_id=worker,
                        source_zip_name=zip_name,
                        source_zip_hf_path=hf_path,
                        expected_root_snapshot_id=_infer_snapshot(worker),
                        scenario_family=_scenario_family(worker, zip_name),
                        batch=_batch(worker),
                        source_tables=table_name,
                        expected_status_hint=status,
                        reason_if_deferred_hint=reason,
                    ),
                )

    planned = _read_csv(SOURCE_FILES["planned_workers"])
    for row in planned.to_dict(orient="records"):
        worker = _clean(row.get("worker_id"))
        if not worker:
            continue
        zip_name = _clean(row.get("zip_name")) or _infer_zip_name(worker)
        snapshot = _clean(row.get("snapshot_id")) or _infer_snapshot(worker)
        hf_path = _infer_hf_path(worker, zip_name)
        _add_ref(
            refs,
            ExpectedRef(
                worker_id=worker,
                source_zip_name=zip_name,
                source_zip_hf_path=hf_path,
                expected_root_snapshot_id=snapshot,
                scenario_family=_scenario_family(worker, zip_name),
                batch=_batch(worker),
                source_tables="planned_workers",
                expected_status_hint=_clean(row.get("plan")),
            ),
        )

    completion = _read_csv(SOURCE_FILES["worker_completion"])
    for row in completion.to_dict(orient="records"):
        worker = _clean(row.get("worker_id"))
        if not worker:
            continue
        zip_name = _clean(row.get("zip_name")) or _infer_zip_name(worker)
        hf_path = _infer_hf_path(worker, zip_name)
        missing_count = _clean(row.get("missing_batch_count"))
        reason = f"worker completion audit missing_batch_count={missing_count}" if missing_count and missing_count != "0" else ""
        _add_ref(
            refs,
            ExpectedRef(
                worker_id=worker,
                source_zip_name=zip_name,
                source_zip_hf_path=hf_path,
                expected_root_snapshot_id=_infer_snapshot(worker),
                scenario_family=_scenario_family(worker, zip_name),
                batch=_batch(worker),
                source_tables="worker_completion",
                expected_status_hint=_clean(row.get("pdf_status")),
                reason_if_deferred_hint=reason,
            ),
        )

    local_recovery = _read_csv(SOURCE_FILES["local_recovery"])
    for row in local_recovery.to_dict(orient="records"):
        worker = _clean(row.get("worker_id"))
        if not worker:
            continue
        zip_name = _infer_zip_name(worker)
        hf_path = _infer_hf_path(worker, zip_name)
        recoverable = _clean(row.get("recoverable_from_extracted"))
        reason = "" if recoverable.lower() == "true" else "not recoverable from local extracted roots"
        _add_ref(
            refs,
            ExpectedRef(
                worker_id=worker,
                source_zip_name=zip_name,
                source_zip_hf_path=hf_path,
                expected_root_snapshot_id=_infer_snapshot(worker),
                scenario_family=_scenario_family(worker, zip_name),
                batch=_batch(worker),
                source_tables="local_recovery",
                expected_status_hint=f"recoverable_from_extracted={recoverable}",
                reason_if_deferred_hint=reason,
            ),
        )

    expected = pd.DataFrame(refs.values())
    if expected.empty:
        return expected
    expected["source_zip_hf_path"] = expected["source_zip_hf_path"].map(lambda x: _clean(x))
    expected["source_zip_name"] = expected["source_zip_name"].map(lambda x: Path(str(x)).name)
    expected = expected.drop_duplicates(subset=["worker_id", "source_zip_name", "source_zip_hf_path"])
    return expected.sort_values(["worker_id", "source_zip_name"]).reset_index(drop=True)


def _hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import HfFolder

        return HfFolder.get_token()
    except Exception:
        return None


def _list_hf_inventory() -> pd.DataFrame:
    from huggingface_hub import HfApi

    token = _hf_token()
    api = HfApi(token=token)
    rows: list[dict[str, Any]] = []
    for item in api.list_repo_tree(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        path_in_repo=HF_PREFIX,
        recursive=True,
        expand=True,
    ):
        path = _clean(getattr(item, "path", ""))
        if not path or not path.lower().endswith(".zip"):
            continue
        name = Path(path).name
        worker = _infer_worker_from_zip(name) or (path.split("/")[-2] if "/" in path else "")
        rows.append(
            {
                "worker_id": worker,
                "source_zip_name": name,
                "source_zip_hf_path": path,
                "hf_size_bytes": getattr(item, "size", None),
                "hf_last_commit": getattr(getattr(item, "last_commit", None), "oid", None),
                "hf_blob_id": getattr(item, "blob_id", None),
                "repo_id": REPO_ID,
                "repo_type": REPO_TYPE,
                "prefix": HF_PREFIX,
            }
        )
    inventory = pd.DataFrame(rows)
    if inventory.empty:
        return inventory
    inventory["hf_size_mb"] = pd.to_numeric(inventory["hf_size_bytes"], errors="coerce") / 1024 / 1024
    return inventory.sort_values(["worker_id", "source_zip_name"]).reset_index(drop=True)


def _available_inventory(expected_vs_hf: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "worker_id",
        "root_id",
        "source_zip_hf_path",
        "expected_source_zip_hf_path",
        "source_zip_name",
        "scenario_family",
        "batch",
        "expected_root_snapshot_id",
        "availability_status",
        "reason_if_deferred",
        "source_tables",
        "hf_size_bytes",
        "hf_size_mb",
    ]
    frame = expected_vs_hf.copy()
    frame["root_id"] = frame["expected_root_snapshot_id"]
    frame["availability_status"] = frame["exists_on_hf"].map(lambda v: "available" if bool(v) else "deferred_source_missing")
    return frame[columns].sort_values(["availability_status", "worker_id", "source_zip_name"]).reset_index(drop=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    expected = _expected_from_sources()
    hf_inventory = _list_hf_inventory()

    if not expected.empty:
        expected = (
            expected.sort_values(["source_zip_name", "source_zip_hf_path"])
            .groupby("source_zip_name", as_index=False)
            .agg(
                {
                    "worker_id": "first",
                    "source_zip_hf_path": "first",
                    "expected_root_snapshot_id": "first",
                    "scenario_family": "first",
                    "batch": "first",
                    "source_tables": lambda values: "|".join(sorted({part for value in values for part in str(value).split("|") if part})),
                    "expected_status_hint": lambda values: "|".join(sorted({str(value) for value in values if _clean(value)})),
                    "reason_if_deferred_hint": lambda values: next((_clean(value) for value in values if _clean(value)), ""),
                }
            )
        )

    if hf_inventory.empty:
        hf_lookup = pd.DataFrame(columns=["source_zip_name", "actual_source_zip_hf_path", "hf_size_bytes", "hf_size_mb"])
    else:
        hf_ranked = hf_inventory.copy()
        # Prefer the canonical worker subdirectory path when both a root-level
        # recovered upload and a worker-subdirectory upload exist for a ZIP name.
        hf_ranked["path_preference_rank"] = hf_ranked.apply(
            lambda row: 0
            if f"/{row['worker_id']}/" in str(row["source_zip_hf_path"])
            else 1,
            axis=1,
        )
        hf_lookup = (
            hf_ranked.sort_values(["source_zip_name", "path_preference_rank", "source_zip_hf_path"])
            .drop_duplicates("source_zip_name")
            .rename(columns={"source_zip_hf_path": "actual_source_zip_hf_path"})
            [["source_zip_name", "actual_source_zip_hf_path", "hf_size_bytes", "hf_size_mb"]]
        )

    expected_vs_hf = expected.merge(hf_lookup, how="left", on="source_zip_name")
    expected_vs_hf = expected_vs_hf.rename(columns={"source_zip_hf_path": "expected_source_zip_hf_path"})
    expected_vs_hf["source_zip_hf_path"] = expected_vs_hf["actual_source_zip_hf_path"].fillna(
        expected_vs_hf["expected_source_zip_hf_path"]
    )
    expected_vs_hf = expected_vs_hf.drop(columns=["actual_source_zip_hf_path"])
    expected_vs_hf["exists_on_hf"] = expected_vs_hf["hf_size_bytes"].notna()
    expected_vs_hf["availability_status"] = expected_vs_hf["exists_on_hf"].map(
        lambda v: "available" if bool(v) else "deferred_source_missing"
    )
    expected_vs_hf["reason_if_deferred"] = expected_vs_hf.apply(
        lambda row: ""
        if bool(row["exists_on_hf"])
        else (_clean(row.get("reason_if_deferred_hint")) or "expected source ZIP is not currently listed on Hugging Face"),
        axis=1,
    )

    missing = expected_vs_hf[~expected_vs_hf["exists_on_hf"]].copy()
    available = _available_inventory(expected_vs_hf)
    available_hf = available[available["availability_status"] == "available"].copy()
    deferred = available[available["availability_status"] != "available"].copy()

    hf_inventory.to_csv(OUT_DIR / "hf_inventory_final.csv", index=False)
    expected.to_csv(OUT_DIR / "expected_source_zips.csv", index=False)
    expected_vs_hf.to_csv(OUT_DIR / "expected_vs_hf_final.csv", index=False)
    missing.to_csv(OUT_DIR / "missing_source_zips_final.csv", index=False)
    deferred.to_csv(OUT_DIR / "deferred_source_missing.csv", index=False)
    available_hf.to_csv(OUT_DIR / "available_hf_roots_for_ac_opf_all48.csv", index=False)

    summary = {
        "artifact": "hf_inventory_final",
        "generated_at_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_id": REPO_ID,
        "repo_type": REPO_TYPE,
        "prefix": HF_PREFIX,
        "hf_zip_count_under_prefix": int(len(hf_inventory)),
        "expected_source_zip_refs": int(len(expected)),
        "present_expected_source_zips": int(expected_vs_hf["exists_on_hf"].sum()),
        "missing_expected_source_zips": int((~expected_vs_hf["exists_on_hf"]).sum()),
        "deferred_source_missing_count": int(len(deferred)),
        "available_ac_opf_all48_rows": int(len(available_hf)),
        "all_expected_present": bool((~expected_vs_hf["exists_on_hf"]).sum() == 0),
        "source_tables_used": {name: str(path) for name, path in SOURCE_FILES.items() if path.exists()},
        "outputs": {
            "hf_inventory_final.csv": str(OUT_DIR / "hf_inventory_final.csv"),
            "expected_source_zips.csv": str(OUT_DIR / "expected_source_zips.csv"),
            "expected_vs_hf_final.csv": str(OUT_DIR / "expected_vs_hf_final.csv"),
            "missing_source_zips_final.csv": str(OUT_DIR / "missing_source_zips_final.csv"),
            "deferred_source_missing.csv": str(OUT_DIR / "deferred_source_missing.csv"),
            "available_hf_roots_for_ac_opf_all48.csv": str(OUT_DIR / "available_hf_roots_for_ac_opf_all48.csv"),
        },
    }
    (OUT_DIR / "hf_inventory_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# HF Inventory Final Implementation Report",
        "",
        f"Generated at UTC: `{summary['generated_at_utc']}`",
        "",
        "## Result",
        "",
        f"- Hugging Face ZIPs under empirical all48 prefix: `{summary['hf_zip_count_under_prefix']}`",
        f"- Expected source ZIP references merged from local manifests: `{summary['expected_source_zip_refs']}`",
        f"- Present expected source ZIPs: `{summary['present_expected_source_zips']}`",
        f"- Missing expected source ZIPs: `{summary['missing_expected_source_zips']}`",
        f"- Deferred source-missing rows: `{summary['deferred_source_missing_count']}`",
        f"- Worker-ready AC OPF all48 rows: `{summary['available_ac_opf_all48_rows']}`",
        "",
        "## Files Changed / Created",
        "",
        "- `scripts/build_hf_inventory_final.py`",
        "- `data/digital_twin_outputs/_manifests/hf_inventory_final/*`",
        "",
        "## Commands Run",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts\\build_hf_inventory_final.py",
        "```",
        "",
        "## Notes",
        "",
        "- The script lists Hugging Face repository files through the API only; it does not download ZIP payloads.",
        "- Hugging Face token is read from the configured environment/cache and is never written to outputs.",
        "- Missing expected ZIPs are not blocking; they are emitted in `deferred_source_missing.csv`.",
    ]
    if summary["missing_expected_source_zips"] == 0:
        report.extend(["", "No expected source ZIPs are missing."])
    else:
        report.extend(
            [
                "",
                "Some expected source ZIPs are still missing and have been marked as deferred source missing.",
            ]
        )
    (OUT_DIR / "IMPLEMENTATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in summary if k not in {"source_tables_used", "outputs"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
