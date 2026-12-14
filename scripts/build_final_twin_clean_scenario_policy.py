"""Build the Final Twin cleaned scenario policy index.

This script does not delete or modify raw scenarios. It produces a dashboard
policy that hides non-demo-safe scenarios by default while preserving summary
and research rows for Admin/Research views.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGE_INDEX = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_pf_support_coverage.json"
DEFAULT_REGION_INDEX = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3" / "region_index.json"
DEFAULT_OPF_BRIDGE = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_opf_pf_scenario_bridge.json"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_clean_scenario_policy.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_clean_scenario_policy.csv"
DEFAULT_REPORT = PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "FINAL_TWIN_SCENARIO_CLEANING_POLICY_REPORT.md"

STRESS_BINS = [-1, 0, 1, 5, 10, 25, 50, 100, float("inf")]
STRESS_LABELS = ["0", "0-1", "1-5", "5-10", "10-25", "25-50", "50-100", "100+"]
EV_BINS = [-1, 0, 1, 3, 5, 10, float("inf")]
EV_LABELS = ["0", "1", "2-3", "4-5", "6-10", "11+"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bucket(value: Any, bins: list[float], labels: list[str]) -> str:
    try:
        number = float(value)
    except Exception:
        return "unknown"
    for idx, label in enumerate(labels):
        if bins[idx] < number <= bins[idx + 1]:
            return label
    return labels[-1]


def family_type(value: Any) -> str:
    text = str(value or "").lower()
    if "opf" in text or "control" in text:
        return "opf_control"
    if text.startswith("production"):
        return "production"
    if text.startswith("boundary"):
        return "boundary"
    if "rare" in text or "infeasible" in text:
        return "rare_infeasible"
    if "active_learning" in text:
        return "active_learning"
    return "other"


def load_coverage(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for record in payload.get("records", []):
        scenario_id = record.get("resolved_scenario_id") or record.get("requested_scenario_id")
        advisory = record.get("advisory_context") or {}
        rows.append({
            "scenario_id": scenario_id,
            "safe_scenario_id": record.get("safe_scenario_id"),
            "region_key": record.get("region_key"),
            "secondary_area_id": record.get("secondary_area_id"),
            "scenario_family": record.get("scenario_family"),
            "coverage_status": record.get("status"),
            "scenario_truth_status": record.get("scenario_truth_status"),
            "primary_class": record.get("primary_class"),
            "overall_tier": record.get("overall_tier"),
            "safe_to_load": bool(record.get("safe_to_load")),
            "support_payload_available": bool(record.get("support_payload_available")),
            "advisory_context_available": advisory.get("status") == "available",
            "safe_for_live_advisory": bool(advisory.get("safe_for_live_advisory")),
            "stress_max": record.get("stress_max"),
            "max_loading_percent": record.get("max_loading_percent"),
            "v_min_pu": record.get("v_min_pu"),
            "pf_converged": record.get("pf_converged"),
            "label_valid": record.get("label_valid"),
            "qa_pass": record.get("qa_pass"),
            "generated_at": record.get("generated_at"),
        })
    return pd.DataFrame(rows)


def load_regions(path: Path) -> pd.DataFrame:
    rows = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(rows)
    keep = [
        "region_key",
        "asset_count",
        "public_station_count",
        "depot_count",
        "scenario_count",
        "valid_scenario_count",
        "worst_stress",
        "min_voltage_pu",
        "max_line_loading_percent",
        "max_trafo_loading_percent",
        "label_class",
    ]
    return df[[column for column in keep if column in df.columns]].copy()


def load_bridge(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["pf_scenario_id", "bridge_status", "opf_dashboard_usable", "match_method", "opf_scenario_id"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not rows:
        return pd.DataFrame(columns=["pf_scenario_id", "bridge_status", "opf_dashboard_usable", "match_method", "opf_scenario_id"])
    df = pd.DataFrame(rows)
    keep = [
        "pf_scenario_id",
        "bridge_status",
        "match_method",
        "candidate_count",
        "usable_candidate_count",
        "opf_dashboard_usable",
        "opf_scenario_id",
        "opf_solver_status",
        "message",
    ]
    return df[[column for column in keep if column in df.columns]].copy()


def build_policy(coverage_path: Path, region_index_path: Path, bridge_path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    coverage = load_coverage(coverage_path)
    regions = load_regions(region_index_path)
    bridge = load_bridge(bridge_path)

    area_stats = coverage.groupby("region_key", dropna=False).agg(
        area_avg_stress_score=("stress_max", "mean"),
        area_max_stress_score=("stress_max", "max"),
        area_safe_scenario_count=("safe_to_load", "sum"),
        area_advisory_ready_count=("advisory_context_available", "sum"),
        area_scenario_count=("scenario_id", "count"),
    ).reset_index()

    policy = coverage.merge(area_stats, on="region_key", how="left")
    policy = policy.merge(regions, on="region_key", how="left")
    if not bridge.empty:
        policy = policy.merge(bridge, left_on="scenario_id", right_on="pf_scenario_id", how="left")
    else:
        policy["bridge_status"] = "bridge_missing"
        policy["opf_dashboard_usable"] = False
        policy["match_method"] = None
        policy["opf_scenario_id"] = None

    public_station_count = pd.to_numeric(policy.get("public_station_count"), errors="coerce")
    asset_count = pd.to_numeric(policy.get("asset_count"), errors="coerce")
    policy["ev_station_count"] = public_station_count.where(public_station_count.notna(), asset_count).fillna(0).astype(int)
    policy["dashboard_primary"] = policy["safe_to_load"].fillna(False).astype(bool)
    policy["live_advisory_ready"] = policy["dashboard_primary"] & policy["advisory_context_available"].fillna(False).astype(bool)
    policy["summary_research_only"] = policy["coverage_status"].astype(str).eq("summary_only")
    policy["opf_bridge_candidate"] = policy["dashboard_primary"] & policy["opf_dashboard_usable"].fillna(False).astype(bool)
    policy["hidden_from_default"] = ~policy["dashboard_primary"]
    policy["data_readiness"] = "hidden"
    policy.loc[policy["summary_research_only"], "data_readiness"] = "summary_research"
    policy.loc[policy["dashboard_primary"], "data_readiness"] = "pf_chart_ready"
    policy.loc[policy["live_advisory_ready"], "data_readiness"] = "live_advisory_ready"
    policy.loc[policy["opf_bridge_candidate"], "data_readiness"] = "opf_bridge_candidate"
    policy["family_type"] = policy["scenario_family"].map(family_type)
    policy["ev_count_bucket"] = policy["ev_station_count"].map(lambda value: bucket(value, EV_BINS, EV_LABELS))
    policy["area_avg_stress_bucket"] = policy["area_avg_stress_score"].map(lambda value: bucket(value, STRESS_BINS, STRESS_LABELS))
    policy["scenario_stress_bucket"] = policy["stress_max"].map(lambda value: bucket(value, STRESS_BINS, STRESS_LABELS))

    bool_columns = [
        "dashboard_primary",
        "live_advisory_ready",
        "summary_research_only",
        "opf_bridge_candidate",
        "hidden_from_default",
    ]
    summary = {
        "schema_version": "final_twin.clean_scenario_policy.v1",
        "generated_at": utc_now(),
        "total_records": int(len(policy)),
        "counts": {column: int(policy[column].fillna(False).astype(bool).sum()) for column in bool_columns},
        "coverage_status_counts": {str(k): int(v) for k, v in policy["coverage_status"].value_counts(dropna=False).items()},
        "data_readiness_counts": {str(k): int(v) for k, v in policy["data_readiness"].value_counts(dropna=False).items()},
        "ev_count_bucket_counts": {str(k): int(v) for k, v in policy["ev_count_bucket"].value_counts(dropna=False).sort_index().items()},
        "area_avg_stress_bucket_counts": {str(k): int(v) for k, v in policy.drop_duplicates("region_key")["area_avg_stress_bucket"].value_counts(dropna=False).sort_index().items()},
        "scenario_stress_bucket_counts": {str(k): int(v) for k, v in policy["scenario_stress_bucket"].value_counts(dropna=False).sort_index().items()},
        "opf_bridge_status_counts": {str(k): int(v) for k, v in policy["bridge_status"].fillna("missing").value_counts(dropna=False).items()},
    }
    output_columns = [
        "scenario_id",
        "safe_scenario_id",
        "region_key",
        "secondary_area_id",
        "scenario_family",
        "family_type",
        "primary_class",
        "overall_tier",
        "coverage_status",
        "scenario_truth_status",
        "dashboard_primary",
        "live_advisory_ready",
        "summary_research_only",
        "opf_bridge_candidate",
        "hidden_from_default",
        "data_readiness",
        "ev_station_count",
        "ev_count_bucket",
        "area_avg_stress_score",
        "area_avg_stress_bucket",
        "area_max_stress_score",
        "area_safe_scenario_count",
        "area_advisory_ready_count",
        "stress_max",
        "scenario_stress_bucket",
        "max_loading_percent",
        "v_min_pu",
        "advisory_context_available",
        "opf_dashboard_usable",
        "bridge_status",
        "match_method",
        "opf_scenario_id",
    ]
    output_columns = [column for column in output_columns if column in policy.columns]
    policy = policy[output_columns].copy()
    payload = {
        "schema_version": summary["schema_version"],
        "summary": summary,
        "records": policy.where(pd.notna(policy), None).to_dict(orient="records"),
    }
    return payload, policy


def write_report(summary: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Twin Scenario Cleaning Policy Report",
        "",
        f"Date: {summary['generated_at']}",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Total scenario records | {summary['total_records']} |",
    ]
    for key, value in summary["counts"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(["", "## Coverage Status Counts", "", "| Status | Count |", "| --- | ---: |"])
    for key, value in summary["coverage_status_counts"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(["", "## EV Count Buckets", "", "| EV station bucket | Scenario count |", "| --- | ---: |"])
    for key, value in summary["ev_count_bucket_counts"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(["", "## Area Average Stress Buckets", "", "| Area stress bucket | Area count |", "| --- | ---: |"])
    for key, value in summary["area_avg_stress_bucket_counts"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend([
        "",
        "## Dashboard Rule",
        "",
        "- Default operator and EV views should show `dashboard_primary = true` scenarios.",
        "- `summary_research_only` rows remain available for Admin/Research QA, but should not be default demo selections.",
        "- `opf_bridge_candidate` rows require the OPF/PF bridge to report a unique solved/regression-valid OPF match.",
        "- No raw data was deleted or mutated by this policy.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-index", type=Path, default=DEFAULT_COVERAGE_INDEX)
    parser.add_argument("--region-index", type=Path, default=DEFAULT_REGION_INDEX)
    parser.add_argument("--opf-bridge", type=Path, default=DEFAULT_OPF_BRIDGE)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload, policy = build_policy(args.coverage_index, args.region_index, args.opf_bridge)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    policy.to_csv(args.output_csv, index=False)
    write_report(payload["summary"], args.report)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
