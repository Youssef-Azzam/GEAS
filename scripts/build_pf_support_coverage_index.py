"""Build PF support coverage indexes for the Final Twin dashboard.

This script is read-only against raw/source data. It joins the static V3
dashboard scenario index with the local PF support policy and parquet roots,
then emits a small contract that the dashboard support API can serve before
the browser attempts heavy scenario-load fetches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_pf_surrogate_v2_dashboard_payload import _matching_scenario_root  # noqa: E402

DEFAULT_POLICY = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "hf_downloads"
    / "intake_registry"
    / "dashboard_v3_latest_area_source_policy.csv"
)
DEFAULT_SCENARIO_INDEX = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3" / "scenario_index.json"
DEFAULT_REGION_ROOT = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3" / "regions"
DEFAULT_TRUTH_INDEX = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_scenario_truth_index.csv"
DEFAULT_ADVISORY_BRIDGE = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_advisory_snapshot_bridge.json"
OUT_DIR = PROJECT_ROOT / "data" / "project_intelligence"
OUT_JSON = OUT_DIR / "final_twin_pf_support_coverage.json"
OUT_CSV = OUT_DIR / "final_twin_pf_support_coverage.csv"
OUT_REPORT = (
    PROJECT_ROOT
    / "docs"
    / "obsidian"
    / "smart_grid_ev_load_integration_rebuild"
    / "FINAL_TWIN_PF_SUPPORT_COVERAGE_REPORT.md"
)

SCHEMA_VERSION = "final_twin.pf_support_coverage.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--scenario-index", type=Path, default=DEFAULT_SCENARIO_INDEX)
    parser.add_argument("--truth-index", type=Path, default=DEFAULT_TRUTH_INDEX)
    parser.add_argument("--advisory-bridge", type=Path, default=DEFAULT_ADVISORY_BRIDGE)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--report", type=Path, default=OUT_REPORT)
    parser.add_argument("--max-areas", type=int, default=None, help="Optional smoke limit.")
    return parser.parse_args()


def safe_key(value: Any) -> str:
    text = str(value or "unknown")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:160] or "unknown"


def normalize_project_path(value: str | Path) -> Path:
    text = str(value).replace("\\", "/")
    for marker in ("/DigitalTwin.2.0/", "DigitalTwin.2.0/"):
        if marker in text:
            suffix = text.split(marker, 1)[1]
            return PROJECT_ROOT.joinpath(*[part for part in suffix.split("/") if part])
    return Path(str(value))


def flag_false(value: Any) -> bool:
    if value is False:
        return True
    return str(value).strip().lower() in {"false", "0", "no", "failed", "fail", "invalid"}


def flag_true(value: Any) -> bool:
    if value is True:
        return True
    return str(value).strip().lower() in {"true", "1", "yes", "passed", "pass", "valid"}


def finite_series(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    if frame.empty:
        return pd.Series([], dtype=bool)
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        if column in frame.columns:
            mask = mask | pd.to_numeric(frame[column], errors="coerce").notna()
    return mask


def jsonable(value: Any) -> Any:
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def bool_or_none(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if flag_true(value):
        return True
    if flag_false(value):
        return False
    return None


def chunk_empty(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "row_count": 0,
        "finite_value_count": 0,
        "chunk_count": 0,
        "missing_reason": reason,
    }


def chunk_from_counts(row_count: int, finite_value_count: int, chunk_count: int, missing_reason: str | None = None) -> dict[str, Any]:
    return {
        "available": bool(row_count > 0),
        "row_count": int(row_count),
        "finite_value_count": int(finite_value_count),
        "chunk_count": int(chunk_count),
        "missing_reason": None if row_count > 0 else missing_reason,
    }


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_static_scenarios(path: Path) -> list[dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    rows = load_json(path, [])
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        region_key = str(row.get("region_key") or safe_key(row.get("secondary_area_id")))
        scenario_id = str(row.get("scenario_id") or "")
        if region_key and scenario_id:
            records[(region_key, scenario_id)] = row

    region_root = path.parent / "regions"
    if region_root.exists():
        for scenario_path in sorted(region_root.glob("*/scenarios.json")):
            region_rows = load_json(scenario_path, [])
            if not isinstance(region_rows, list):
                continue
            for row in region_rows:
                if not isinstance(row, dict):
                    continue
                region_key = str(row.get("region_key") or scenario_path.parent.name)
                scenario_id = str(row.get("scenario_id") or "")
                if region_key and scenario_id:
                    records[(region_key, scenario_id)] = row
    return list(records.values())


def load_truth_map(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    result: dict[tuple[str, str], str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("bundle_key") != "v3":
                continue
            scenario_id = row.get("scenario_id") or ""
            region_key = row.get("region_key") or ""
            status = row.get("scenario_truth_status") or ""
            if scenario_id and region_key and status:
                result[(region_key, scenario_id)] = status
    return result


def load_advisory_map(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    payload = load_json(path, {})
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for item in payload.get("mappings") or []:
        if not isinstance(item, dict):
            continue
        region_key = str(item.get("region_key") or "")
        scenario_id = str(item.get("scenario_id") or "")
        if region_key and scenario_id:
            result[(region_key, scenario_id)] = item
    return result


def read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception:
        frame = pd.read_parquet(path)
        if columns:
            keep = [column for column in columns if column in frame.columns]
            return frame[keep].copy()
        return frame


def grouped_counts(frame: pd.DataFrame, value_columns: list[str], *, step_column: str = "time_index", chunk_step_size: int = 1) -> dict[str, dict[str, int]]:
    if frame.empty or "scenario_id" not in frame.columns:
        return {}
    work = frame.copy()
    work["_finite_value"] = finite_series(work, value_columns)
    if step_column in work.columns:
        work["_step_value"] = pd.to_numeric(work[step_column], errors="coerce")
    else:
        work["_step_value"] = pd.NA
    result: dict[str, dict[str, int]] = {}
    grouped = work.groupby("scenario_id", dropna=False)
    for scenario_id, group in grouped:
        unique_steps = int(group["_step_value"].dropna().nunique())
        chunk_count = int(math.ceil(unique_steps / chunk_step_size)) if unique_steps else 0
        result[str(scenario_id)] = {
            "row_count": int(len(group)),
            "finite_value_count": int(group["_finite_value"].sum()),
            "chunk_count": chunk_count,
        }
    return result


def classify_static_truth(row: dict[str, Any]) -> str:
    family = str(row.get("scenario_family") or row.get("scenario_id") or "").lower()
    invalid_reason = str(row.get("invalid_reason") or "").strip()
    if (
        flag_false(row.get("pf_converged"))
        or flag_false(row.get("label_valid_for_gnn"))
        or flag_false(row.get("label_valid"))
        or flag_false(row.get("qa_pass"))
        or invalid_reason
    ):
        return "unsolved_or_invalid_pf"
    if "opf" in family or "control" in family or "repair" in family:
        return "opf_proxy_control"
    if flag_true(row.get("pf_converged")) and (flag_true(row.get("label_valid_for_gnn")) or flag_true(row.get("label_valid"))):
        return "solved_pf_summary_only"
    if "proxy" in family or "soft" in family:
        return "soft_or_proxy_pf"
    return "static_topology_only"


def coverage_status_for(truth_status: str, chunks: dict[str, dict[str, Any]], support_root_available: bool, valid_label: bool) -> tuple[str, bool]:
    if truth_status == "unsolved_or_invalid_pf" or not valid_label:
        return "unsolved_or_invalid_pf", False
    if truth_status == "opf_proxy_control":
        support = support_root_available and any(part.get("available") for part in chunks.values())
        return "opf_proxy_control", support
    if truth_status == "soft_or_proxy_pf":
        return "soft_or_proxy_pf", False
    if not support_root_available:
        return ("summary_only" if truth_status == "solved_pf_summary_only" else "static_topology_only"), False
    available_parts = [part.get("available") for part in chunks.values()]
    if all(available_parts):
        return "support_backed", True
    if any(available_parts):
        return "support_partial", True
    return "summary_only", False


def base_record(
    row: dict[str, Any],
    truth_status: str,
    advisory_map: dict[tuple[str, str], dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    region_key = str(row.get("region_key") or safe_key(row.get("secondary_area_id")))
    scenario_id = str(row.get("scenario_id") or "")
    advisory = advisory_map.get((region_key, scenario_id))
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "summary_only" if truth_status == "solved_pf_summary_only" else truth_status,
        "safe_to_load": False,
        "support_payload_available": False,
        "region_key": region_key,
        "secondary_area_id": row.get("secondary_area_id") or row.get("ukpn_region_id"),
        "requested_scenario_id": scenario_id,
        "resolved_scenario_id": scenario_id,
        "safe_scenario_id": safe_key(scenario_id),
        "scenario_family": row.get("scenario_family") or row.get("scenario_name"),
        "scenario_truth_status": truth_status,
        "primary_class": row.get("primary_class"),
        "overall_tier": row.get("overall_tier"),
        "stress_max": jsonable(row.get("stress_max") or row.get("stress_score")),
        "max_loading_percent": jsonable(row.get("max_loading_percent")),
        "v_min_pu": jsonable(row.get("v_min_pu")),
        "pf_converged": bool_or_none(row.get("pf_converged")),
        "label_valid": bool_or_none(row.get("label_valid")),
        "label_valid_for_gnn": bool_or_none(row.get("label_valid_for_gnn")),
        "qa_pass": bool_or_none(row.get("qa_pass")),
        "invalid_reason": row.get("invalid_reason") or None,
        "chunks": {
            "injections": chunk_empty("support_payload_not_scanned"),
            "pf_buses": chunk_empty("support_payload_not_scanned"),
            "pf_edges": chunk_empty("support_payload_not_scanned"),
        },
        "advisory_context": {
            "status": "available" if advisory else "missing",
            "safe_for_live_advisory": bool(advisory and advisory.get("safe_for_live_advisory")),
            "snapshot_id": advisory.get("snapshot_id") if advisory else None,
            "sequence_id": advisory.get("sequence_id") if advisory else None,
            "match_status": advisory.get("match_status") if advisory else "missing_exact_mapping",
        },
        "candidate_count": 1,
        "candidates": [],
        "message": "Static scenario summary is available; detailed PF support coverage has not been proven for this row.",
        "generated_at": generated_at,
    }


def update_records_for_root(
    records_by_key: dict[tuple[str, str], dict[str, Any]],
    root: Path,
    area_ids: list[str],
    missing_source_files: Counter[str],
) -> None:
    required = ["labels.parquet", "pf_node_labels.parquet", "pf_edge_labels.parquet", "per_step_summary.parquet"]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        for name in missing:
            missing_source_files[name] += len(area_ids)
        for area_id in area_ids:
            region_key = safe_key(area_id)
            for (key_region, _scenario_id), record in records_by_key.items():
                if key_region == region_key:
                    record["message"] = f"PF support root is unavailable or missing required files: {', '.join(missing)}."
        return

    labels = read_parquet(
        root / "labels.parquet",
        [
            "scenario_id",
            "secondary_area_id",
            "scenario_family",
            "primary_class",
            "overall_tier",
            "stress_score",
            "v_min_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "pf_converged",
            "label_valid",
            "label_valid_for_gnn",
            "qa_pass",
            "invalid_reason",
        ],
    )
    labels = labels[labels["secondary_area_id"].astype(str).isin(area_ids)].copy()
    node_counts = grouped_counts(
        read_parquet(root / "pf_node_labels.parquet", ["scenario_id", "secondary_area_id", "time_index", "vm_pu"]),
        ["vm_pu"],
        chunk_step_size=1,
    )
    edge_counts = grouped_counts(
        read_parquet(root / "pf_edge_labels.parquet", ["scenario_id", "secondary_area_id", "time_index", "loading_percent"]),
        ["loading_percent"],
        chunk_step_size=1,
    )
    try:
        scenario_root = _matching_scenario_root(root)
        injections = read_parquet(
            scenario_root / "injection_timeseries.parquet",
            ["scenario_id", "secondary_area_id", "time_index", "p_kw", "q_kvar"],
        )
    except Exception:
        injections = pd.DataFrame()
    if not injections.empty and "secondary_area_id" in injections:
        injections = injections[injections["secondary_area_id"].astype(str).isin(area_ids)].copy()
    injection_counts = grouped_counts(injections, ["p_kw", "q_kvar"], chunk_step_size=4)

    if labels.empty:
        return
    for label in labels.to_dict(orient="records"):
        scenario_id = str(label.get("scenario_id") or "")
        region_key = safe_key(label.get("secondary_area_id"))
        record = records_by_key.get((region_key, scenario_id))
        if not record:
            continue
        valid_label = not (
            flag_false(label.get("pf_converged"))
            or flag_false(label.get("label_valid_for_gnn"))
            or flag_false(label.get("label_valid"))
            or flag_false(label.get("qa_pass"))
            or bool(str(label.get("invalid_reason") or "").strip())
        )
        chunks = {
            "injections": chunk_from_counts(**injection_counts.get(scenario_id, {"row_count": 0, "finite_value_count": 0, "chunk_count": 0}), missing_reason="no_injection_rows"),
            "pf_buses": chunk_from_counts(**node_counts.get(scenario_id, {"row_count": 0, "finite_value_count": 0, "chunk_count": 0}), missing_reason="no_pf_bus_rows"),
            "pf_edges": chunk_from_counts(**edge_counts.get(scenario_id, {"row_count": 0, "finite_value_count": 0, "chunk_count": 0}), missing_reason="no_pf_edge_rows"),
        }
        status, support_available = coverage_status_for(
            str(record.get("scenario_truth_status") or ""),
            chunks,
            support_root_available=True,
            valid_label=valid_label,
        )
        record.update({
            "status": status,
            "safe_to_load": bool(support_available),
            "support_payload_available": bool(support_available),
            "scenario_family": label.get("scenario_family") or record.get("scenario_family"),
            "primary_class": label.get("primary_class") or record.get("primary_class"),
            "overall_tier": label.get("overall_tier") or record.get("overall_tier"),
            "stress_max": jsonable(label.get("stress_score") if label.get("stress_score") is not None else record.get("stress_max")),
            "max_loading_percent": jsonable(max(
                float(label.get("max_line_loading_percent") or 0),
                float(label.get("max_trafo_loading_percent") or 0),
            )),
            "v_min_pu": jsonable(label.get("v_min_pu")),
            "pf_converged": bool_or_none(label.get("pf_converged")),
            "label_valid": bool_or_none(label.get("label_valid")),
            "label_valid_for_gnn": bool_or_none(label.get("label_valid_for_gnn")),
            "qa_pass": bool_or_none(label.get("qa_pass")),
            "invalid_reason": label.get("invalid_reason") or None,
            "chunks": chunks,
            "message": (
                "Detailed support PF replay is available."
                if status == "support_backed"
                else "Support PF source is present but one or more chunk groups are partial."
                if status == "support_partial"
                else "Scenario is an OPF/proxy/control case; support rows may exist but should not be sold as plain solved replay."
                if status == "opf_proxy_control"
                else "Scenario labels are invalid or nonconverged."
                if status == "unsolved_or_invalid_pf"
                else record.get("message")
            ),
        })


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "schema_version",
        "status",
        "safe_to_load",
        "support_payload_available",
        "region_key",
        "secondary_area_id",
        "requested_scenario_id",
        "resolved_scenario_id",
        "safe_scenario_id",
        "scenario_family",
        "scenario_truth_status",
        "primary_class",
        "overall_tier",
        "stress_max",
        "max_loading_percent",
        "v_min_pu",
        "pf_converged",
        "label_valid",
        "label_valid_for_gnn",
        "qa_pass",
        "invalid_reason",
        "injections_available",
        "injections_row_count",
        "injections_finite_value_count",
        "injections_chunk_count",
        "pf_buses_available",
        "pf_buses_row_count",
        "pf_buses_finite_value_count",
        "pf_buses_chunk_count",
        "pf_edges_available",
        "pf_edges_row_count",
        "pf_edges_finite_value_count",
        "pf_edges_chunk_count",
        "advisory_context_status",
        "safe_for_live_advisory",
        "message",
        "generated_at",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            chunks = record.get("chunks") or {}
            advisory = record.get("advisory_context") or {}
            row = {
                **{key: record.get(key) for key in fieldnames if key in record},
                "injections_available": chunks.get("injections", {}).get("available"),
                "injections_row_count": chunks.get("injections", {}).get("row_count"),
                "injections_finite_value_count": chunks.get("injections", {}).get("finite_value_count"),
                "injections_chunk_count": chunks.get("injections", {}).get("chunk_count"),
                "pf_buses_available": chunks.get("pf_buses", {}).get("available"),
                "pf_buses_row_count": chunks.get("pf_buses", {}).get("row_count"),
                "pf_buses_finite_value_count": chunks.get("pf_buses", {}).get("finite_value_count"),
                "pf_buses_chunk_count": chunks.get("pf_buses", {}).get("chunk_count"),
                "pf_edges_available": chunks.get("pf_edges", {}).get("available"),
                "pf_edges_row_count": chunks.get("pf_edges", {}).get("row_count"),
                "pf_edges_finite_value_count": chunks.get("pf_edges", {}).get("finite_value_count"),
                "pf_edges_chunk_count": chunks.get("pf_edges", {}).get("chunk_count"),
                "advisory_context_status": advisory.get("status"),
                "safe_for_live_advisory": advisory.get("safe_for_live_advisory"),
            }
            writer.writerow(row)


def report_text(summary: dict[str, Any], out_json: Path, out_csv: Path) -> str:
    def rel(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(PROJECT_ROOT))
        except Exception:
            return str(path)

    status_rows = "\n".join(f"| `{key}` | {value} |" for key, value in sorted(summary["by_status"].items()))
    missing_rows = "\n".join(f"| `{key}` | {value} |" for key, value in sorted(summary["missing_source_files"].items())) or "| none | 0 |"
    return f"""# Final Twin PF Support Coverage Report

Date: 2026-06-17

Status: Generated by `scripts/build_pf_support_coverage_index.py`.

## Purpose

This report records which `/final-twin` scenarios have local PF support payload evidence before the dashboard attempts heavy chart fetches.

## Outputs

- `{rel(out_json)}`
- `{rel(out_csv)}`

## Summary

| Metric | Value |
| --- | ---: |
| Scenario records | {summary["record_count"]} |
| Regions | {summary["region_count"]} |
| Support payload available | {summary["support_payload_available_count"]} |
| Safe to load | {summary["safe_to_load_count"]} |
| Advisory context available | {summary["advisory_context_available_count"]} |

## Status Counts

| Status | Count |
| --- | ---: |
{status_rows}

## Missing Source Files

| Missing file | Affected areas |
| --- | ---: |
{missing_rows}

## Golden Route Check

The golden region `phase3_9_secondary_area_LPN-S000000006019` is included when its local V3 physical parquet root is present. Exact scenario support status should be verified from the generated JSON or the support API endpoint:

`/api/pf-surrogate/areas/phase3_9_secondary_area_LPN-S000000006019/scenario-coverage`

## Truth Boundaries

- `summary_only` means static scenario labels exist, but detailed local PF chunks were not proven.
- `support_backed` means injections, PF bus rows, and PF edge rows are present for the scenario.
- `support_partial` means some support evidence exists, but at least one chunk group is missing.
- Advisory context is exact-match only. Missing context does not become a fixture approval.
- No OPF overlays, station sessions, or model outputs were generated by this script.
"""


def main() -> int:
    args = parse_args()
    generated_at = datetime.now(timezone.utc).isoformat()
    scenarios = load_static_scenarios(args.scenario_index)
    if args.max_areas:
        keep_regions = {row.get("region_key") for row in scenarios[: args.max_areas * 14]}
        scenarios = [row for row in scenarios if row.get("region_key") in keep_regions]
    truth_map = load_truth_map(args.truth_index)
    advisory_map = load_advisory_map(args.advisory_bridge)

    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in scenarios:
        region_key = str(row.get("region_key") or safe_key(row.get("secondary_area_id")))
        scenario_id = str(row.get("scenario_id") or "")
        if not scenario_id:
            continue
        truth_status = truth_map.get((region_key, scenario_id)) or classify_static_truth(row)
        records_by_key[(region_key, scenario_id)] = base_record(row, truth_status, advisory_map, generated_at)

    missing_source_files: Counter[str] = Counter()
    policy_missing = not args.policy.exists()
    if not policy_missing:
        policy = pd.read_csv(args.policy)
        if args.max_areas:
            area_keep = set({record["secondary_area_id"] for record in records_by_key.values()})
            policy = policy[policy["secondary_area_id"].astype(str).isin(area_keep)].copy()
        for root_text, group in policy.groupby("keep_root", dropna=False):
            root = normalize_project_path(root_text)
            area_ids = sorted(str(value) for value in group["secondary_area_id"].dropna().astype(str).unique().tolist())
            if not root.exists():
                missing_source_files["support_root_missing"] += len(area_ids)
                continue
            try:
                update_records_for_root(records_by_key, root, area_ids, missing_source_files)
            except Exception as exc:
                missing_source_files[f"root_scan_error:{exc.__class__.__name__}"] += len(area_ids)

    records = list(records_by_key.values())
    by_status = Counter(record["status"] for record in records)
    summary = {
        "generated_at": generated_at,
        "schema_version": SCHEMA_VERSION,
        "record_count": len(records),
        "region_count": len({record["region_key"] for record in records}),
        "support_payload_available_count": sum(1 for record in records if record.get("support_payload_available")),
        "safe_to_load_count": sum(1 for record in records if record.get("safe_to_load")),
        "advisory_context_available_count": sum(1 for record in records if record.get("advisory_context", {}).get("status") == "available"),
        "by_status": dict(by_status),
        "missing_inputs": [str(args.policy)] if policy_missing else [],
        "missing_source_files": dict(missing_source_files),
    }
    payload = {
        "index_version": "final_twin_pf_support_coverage_v1",
        "schema_version": SCHEMA_VERSION,
        "summary": summary,
        "records": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    write_csv(args.out_csv, records)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text(summary, args.out_json, args.out_csv), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
