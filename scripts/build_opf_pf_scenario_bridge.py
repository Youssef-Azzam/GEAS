"""Build a PF-to-OPF scenario bridge for the Final Twin dashboard.

The bridge is intentionally conservative: OPF data can only become
dashboard-usable when it is solved, regression-valid, and maps uniquely to a
PF scenario key. Raw PF and OPF datasets are never modified.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGE_INDEX = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_pf_support_coverage.json"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_opf_pf_scenario_bridge.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_opf_pf_scenario_bridge.csv"
DEFAULT_REPORT = PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "FINAL_TWIN_OPF_PF_SCENARIO_BRIDGE_REPORT.md"
DEFAULT_OPF_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "training_datasets" / "opf_ac_ev_surrogate"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_area(value: Any) -> str:
    text = str(value or "")
    return text.replace(":", "_").replace("LPN-S", "LPN_S")


def base_family(value: Any) -> str:
    text = str(value or "")
    return re.sub(r"_eb\d+_\d+$", "", text)


def latest_opf_table(opf_root: Path = DEFAULT_OPF_ROOT) -> Path:
    candidates = sorted(
        [path for path in opf_root.glob("full_*/scenario_learning_table.parquet") if path.exists()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No OPF scenario_learning_table.parquet found under {opf_root}")
    return candidates[0]


def load_pf_coverage(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    rows = []
    for record in records:
        scenario_id = record.get("resolved_scenario_id") or record.get("requested_scenario_id")
        area_id = record.get("secondary_area_id") or record.get("region_key")
        advisory = record.get("advisory_context") or {}
        rows.append({
            "pf_scenario_id": scenario_id,
            "region_key": record.get("region_key"),
            "secondary_area_id": record.get("secondary_area_id"),
            "area_norm": normalize_area(area_id),
            "scenario_family": record.get("scenario_family"),
            "scenario_family_base": base_family(record.get("scenario_family")),
            "coverage_status": record.get("status"),
            "safe_to_load": bool(record.get("safe_to_load")),
            "support_payload_available": bool(record.get("support_payload_available")),
            "advisory_context_available": advisory.get("status") == "available",
            "overall_tier": record.get("overall_tier"),
            "primary_class": record.get("primary_class"),
            "stress_max": record.get("stress_max"),
        })
    return pd.DataFrame(rows)


def load_opf_scenarios(path: Path) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "solver_status_detail",
        "valid_for_regression",
        "valid_for_policy_training",
        "valid_for_status_classification",
        "all48_complete",
        "timesteps_solved",
        "timesteps_post_pf_converged",
        "invalid_reason",
    ]
    df = pd.read_parquet(path, columns=columns)
    df = df.drop_duplicates("scenario_id").copy()
    df["area_norm"] = df["secondary_area_id"].map(normalize_area)
    df["scenario_family_base"] = df["scenario_family"].map(base_family)
    df["opf_solved_valid"] = (
        df["solver_status_detail"].astype(str).eq("solved")
        & df["valid_for_regression"].fillna(False).astype(bool)
    )
    return df


def index_opf(df: pd.DataFrame) -> dict[str, dict[Any, pd.DataFrame]]:
    return {
        "exact": {key: group for key, group in df.groupby("scenario_id", dropna=False)},
        "area_family": {key: group for key, group in df.groupby(["area_norm", "scenario_family"], dropna=False)},
        "area_base_family": {key: group for key, group in df.groupby(["area_norm", "scenario_family_base"], dropna=False)},
    }


def bridge_for_pf_row(row: pd.Series, opf_index: dict[str, dict[Any, pd.DataFrame]]) -> dict[str, Any]:
    lookups = [
        ("exact_full_scenario_id", row["pf_scenario_id"], "exact"),
        ("area_scenario_family", (row["area_norm"], row["scenario_family"]), "area_family"),
        ("area_base_family", (row["area_norm"], row["scenario_family_base"]), "area_base_family"),
    ]
    candidates = pd.DataFrame()
    match_method = "unmatched"
    for method, key, index_name in lookups:
        group = opf_index[index_name].get(key)
        if group is not None and not group.empty:
            candidates = group
            match_method = method
            break

    if candidates.empty:
        return {
            "bridge_status": "unmatched",
            "match_method": "unmatched",
            "candidate_count": 0,
            "usable_candidate_count": 0,
            "opf_dashboard_usable": False,
            "opf_scenario_id": None,
            "opf_solver_status": None,
            "opf_invalid_reason": None,
            "message": "No OPF scenario matched this PF scenario by exact id, area/family, or area/base-family.",
        }

    usable = candidates[candidates["opf_solved_valid"]].copy()
    if len(usable) == 1:
        opf = usable.iloc[0]
        return {
            "bridge_status": "unique_usable",
            "match_method": match_method,
            "candidate_count": int(len(candidates)),
            "usable_candidate_count": 1,
            "opf_dashboard_usable": bool(row["safe_to_load"]),
            "opf_scenario_id": opf.get("scenario_id"),
            "opf_solver_status": opf.get("solver_status_detail"),
            "opf_invalid_reason": opf.get("invalid_reason"),
            "opf_all48_complete": bool(opf.get("all48_complete")),
            "message": "Unique solved and regression-valid OPF row matched this PF scenario key.",
        }
    if len(usable) > 1:
        return {
            "bridge_status": "ambiguous_usable",
            "match_method": match_method,
            "candidate_count": int(len(candidates)),
            "usable_candidate_count": int(len(usable)),
            "opf_dashboard_usable": False,
            "opf_scenario_id": None,
            "opf_solver_status": None,
            "opf_invalid_reason": None,
            "message": "Multiple solved OPF rows matched this PF key; exact lineage bridge is required before dashboard use.",
        }

    status_counts = candidates["solver_status_detail"].astype(str).value_counts().to_dict()
    return {
        "bridge_status": "matched_not_usable",
        "match_method": match_method,
        "candidate_count": int(len(candidates)),
        "usable_candidate_count": 0,
        "opf_dashboard_usable": False,
        "opf_scenario_id": None,
        "opf_solver_status": json.dumps(status_counts, sort_keys=True),
        "opf_invalid_reason": None,
        "message": "OPF rows matched, but none are solved and regression-valid.",
    }


def build_bridge(coverage_path: Path, opf_table: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    pf = load_pf_coverage(coverage_path)
    opf = load_opf_scenarios(opf_table)
    opf_index = index_opf(opf)

    rows = []
    for _, row in pf.iterrows():
        bridge = bridge_for_pf_row(row, opf_index)
        rows.append({**row.to_dict(), **bridge})
    bridge_df = pd.DataFrame(rows)

    summary = {
        "schema_version": "final_twin.opf_pf_scenario_bridge.v1",
        "generated_at": utc_now(),
        "pf_coverage_records": int(len(pf)),
        "opf_table": str(opf_table.relative_to(PROJECT_ROOT) if opf_table.is_relative_to(PROJECT_ROOT) else opf_table),
        "opf_unique_scenarios": int(opf["scenario_id"].nunique()),
        "opf_solved_valid_scenarios": int(opf["opf_solved_valid"].sum()),
        "bridge_status_counts": {str(k): int(v) for k, v in bridge_df["bridge_status"].value_counts(dropna=False).items()},
        "opf_dashboard_usable_count": int(bridge_df["opf_dashboard_usable"].fillna(False).astype(bool).sum()),
        "pf_safe_with_unique_usable_opf": int((bridge_df["safe_to_load"].fillna(False).astype(bool) & bridge_df["bridge_status"].eq("unique_usable")).sum()),
        "exact_overlap_count": int(bridge_df["match_method"].eq("exact_full_scenario_id").sum()),
        "exact_overlap_dashboard_usable_count": int((bridge_df["match_method"].eq("exact_full_scenario_id") & bridge_df["opf_dashboard_usable"]).sum()),
    }
    payload = {
        "schema_version": summary["schema_version"],
        "summary": summary,
        "records": bridge_df.where(pd.notna(bridge_df), None).to_dict(orient="records"),
    }
    return payload, bridge_df


def write_report(summary: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Twin OPF/PF Scenario Bridge Report",
        "",
        f"Date: {summary['generated_at']}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| PF coverage records | {summary['pf_coverage_records']} |",
        f"| OPF unique scenarios | {summary['opf_unique_scenarios']} |",
        f"| OPF solved/valid scenarios | {summary['opf_solved_valid_scenarios']} |",
        f"| OPF dashboard-usable PF mappings | {summary['opf_dashboard_usable_count']} |",
        f"| PF safe with unique usable OPF | {summary['pf_safe_with_unique_usable_opf']} |",
        f"| Exact overlap count | {summary['exact_overlap_count']} |",
        f"| Exact overlap dashboard usable | {summary['exact_overlap_dashboard_usable_count']} |",
        "",
        "## Bridge Status Counts",
        "",
        "| Status | Count |",
        "| --- | ---: |",
    ]
    for status, count in summary["bridge_status_counts"].items():
        lines.append(f"| `{status}` | {count} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- Raw full scenario ID equality is not sufficient OPF truth.",
        "- OPF dashboard use requires a unique solved/regression-valid OPF row and a PF-safe scenario.",
        "- Ambiguous OPF matches remain bridge candidates only; they must not enable final OPF overlays.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-index", type=Path, default=DEFAULT_COVERAGE_INDEX)
    parser.add_argument("--opf-table", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    opf_table = args.opf_table or latest_opf_table()
    payload, bridge_df = build_bridge(args.coverage_index, opf_table)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    bridge_df.to_csv(args.output_csv, index=False)
    write_report(payload["summary"], args.report)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
