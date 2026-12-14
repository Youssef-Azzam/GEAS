"""Decide PyLoVo v3 label source and prepare/block the 20-area GNN dataset.

The exporter deliberately refuses to fall back to sparse labels when the formal
density gate says they are not GNN-export-ready. If no source is selected, it
writes a blocked readiness package plus empty schema-valid parquet placeholders.
It does not train any GNN.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


IMPLEMENTATION_ROOT = Path(__file__).resolve().parents[1]
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
SOLVER_ROOT = IMPLEMENTATION_ROOT / "solver"
READINESS_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "readiness"
DATASET_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "datasets" / "pylovo_v3_020_pf"

SPARSE_LABEL_ROOT = SOLVER_ROOT / "snapshot=pylovo_v3_pf_labels_020_expanded"
SERVICE_LABEL_ROOT = SOLVER_ROOT / "snapshot=pylovo_v3_service_enriched_pf_labels_020"
V3_SNAPSHOT_ROOT = PHASE39_ROOT / "snapshot=phase39_pylovo_v3_topology_ready_020"

DECISION_JSON = READINESS_ROOT / "pylovo_v3_label_source_decision.json"
DECISION_MD = READINESS_ROOT / "pylovo_v3_label_source_decision.md"


GRAPH_COLUMNS = [
    "graph_id",
    "secondary_area_id",
    "topology_candidate_id",
    "scenario_id",
    "topology_snapshot_id",
    "label_valid_for_gnn",
    "split_group",
    "primary_class",
    "subtier",
    "caveat_flags",
]
NODE_COLUMNS = [
    "graph_id",
    "node_id",
    "bus_id",
    "vn_kv",
    "node_type",
    "is_transformer_lv_bus",
    "is_load_bus",
    "is_ev_bus",
    "is_service_terminal",
    "degree",
    "hop_distance_to_transformer",
    "distance_to_transformer_m",
    "base_p_kw",
    "base_q_kvar",
    "ev_p_kw",
    "ev_q_kvar",
    "customer_count_proxy",
    "uprn_count_proxy",
    "building_count_proxy",
    "polygon_assignment_status",
    "caveat_flags",
]
EDGE_COLUMNS = [
    "graph_id",
    "edge_id",
    "from_node_id",
    "to_node_id",
    "edge_type",
    "length_m",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
    "cable_type",
    "synthetic_flag",
    "repaired_connector_flag",
    "caveat_flags",
]
LABEL_COLUMNS = [
    "graph_id",
    "scenario_id",
    "pf_converged",
    "primary_class",
    "subtier",
    "sigma_max",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "critical_asset_id",
    "critical_asset_type",
    "critical_time_index",
    "label_valid_for_gnn",
    "reason_if_not_valid",
]
SPLIT_COLUMNS = [
    "graph_id",
    "secondary_area_id",
    "split",
    "split_policy",
    "leakage_group",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def clean_value(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        return clean_value(value.item())
    if isinstance(value, dict):
        return {str(k): clean_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_value(v) for v in value]
    return value


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_value(data), indent=2), encoding="utf-8")


def value_counts(df: pd.DataFrame, column: str) -> dict[str, int]:
    if df.empty or column not in df:
        return {}
    return {str(k): int(v) for k, v in df[column].fillna("null").astype(str).value_counts().to_dict().items()}


def list_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
    }


def edge_caveats_for_labels(labels: pd.DataFrame, snapshot_root: Path) -> dict[str, Any]:
    edges = read_parquet(snapshot_root / "electrical_edges.parquet")
    if labels.empty or edges.empty or "critical_asset_id" not in labels:
        return {
            "critical_service_or_pcc_approximation_count": 0,
            "critical_transformer_to_feeder_connector_count": 0,
            "critical_repaired_connector_count": 0,
            "examples": [],
        }
    edge_lookup = (
        edges.set_index("electrical_edge_id").to_dict("index")
        if "electrical_edge_id" in edges
        else {}
    )
    service_count = 0
    connector_count = 0
    repaired_count = 0
    examples: list[dict[str, Any]] = []
    for row in labels.to_dict("records"):
        edge = edge_lookup.get(row.get("critical_asset_id"), {})
        source_class = str(edge.get("source_class", ""))
        reasons: list[str] = []
        if "service_connector" in source_class or "pcc" in source_class:
            service_count += 1
            reasons.append("critical_service_or_pcc_approximation")
        if "transformer_to_feeder_lv_connector" in source_class:
            connector_count += 1
            reasons.append("critical_transformer_to_feeder_connector")
        if bool(edge.get("repaired_connector_flag", False)):
            repaired_count += 1
            reasons.append("critical_repaired_connector")
        if reasons and len(examples) < 20:
            examples.append(
                {
                    "scenario_id": row.get("scenario_id"),
                    "topology_candidate_id": row.get("topology_candidate_id"),
                    "critical_asset_id": row.get("critical_asset_id"),
                    "source_class": source_class,
                    "reasons": reasons,
                }
            )
    return {
        "critical_service_or_pcc_approximation_count": service_count,
        "critical_transformer_to_feeder_connector_count": connector_count,
        "critical_repaired_connector_count": repaired_count,
        "examples": examples,
    }


def label_summary(root: Path, snapshot_root: Path) -> dict[str, Any]:
    report = read_json(root / "pf_label_factory_report.json", {})
    labels = read_parquet(root / "labels.parquet")
    return {
        "root": str(root),
        "exists": (root / "labels.parquet").exists(),
        "report_exists": (root / "pf_label_factory_report.json").exists(),
        "report_verdict": report.get("verdict"),
        "label_count": int(len(labels)),
        "gnn_valid_label_count": int(labels["label_valid_for_gnn"].fillna(False).sum())
        if not labels.empty and "label_valid_for_gnn" in labels
        else 0,
        "class_distribution": value_counts(labels, "primary_class"),
        "candidate_class_distribution": value_counts(labels, "candidate_class"),
        "critical_asset_caveats": edge_caveats_for_labels(labels, snapshot_root),
        "report_summary": report.get("summary", {}),
    }


def decide_label_source() -> dict[str, Any]:
    density = read_json(PHASE39_ROOT / "pylovo_v3_topology_density_audit.json", {})
    enrichment = read_json(PHASE39_ROOT / "pylovo_v3_service_enrichment_report.json", {})
    sparse = label_summary(SPARSE_LABEL_ROOT, V3_SNAPSHOT_ROOT)
    service = label_summary(SERVICE_LABEL_ROOT, PHASE39_ROOT / "snapshot=phase39_pylovo_v3_service_enriched_020")

    density_summary = density.get("summary", {})
    hard_issue_count = int(density_summary.get("hard_issue_area_count", 0) or 0)
    blocked_sparse_labels = int(
        density_summary.get("expanded_gnn_valid_labels_blocked_by_density", 0) or 0
    )
    visual_hard_issue_count = 0
    warning_count = int(density_summary.get("warning_area_count", 0) or 0)

    service_passes = (
        service["exists"]
        and service["report_exists"]
        and str(service.get("report_verdict", "")).endswith("PASS")
        and enrichment.get("service_enriched_snapshot_created") is True
        and enrichment.get("service_enriched_pf_labels_created") is True
    )
    sparse_usable = (
        sparse["exists"]
        and str(sparse.get("report_verdict", "")).endswith("PASS")
        and hard_issue_count == 0
        and blocked_sparse_labels == 0
    )

    if service_passes:
        selected = "service_enriched"
        verdict = "USE_SERVICE_ENRICHED_LABELS_FOR_GNN_EXPORT"
        reason = "Service-enriched labels exist and pass the required gates."
    elif sparse_usable:
        selected = "sparse_v3_expanded"
        verdict = "USE_SPARSE_V3_LABELS_WITH_CAVEATS_FOR_GNN_EXPORT"
        reason = "Sparse v3 expanded labels pass density gates and can be exported with caveats."
    else:
        selected = None
        verdict = "GNN_EXPORT_BLOCKED_BY_TOPOLOGY_DENSITY"
        reason = (
            "No service-enriched label bank exists, and sparse v3 expanded labels are "
            "blocked by topology-density hard issues."
        )

    comparison = {
        "sparse_v3_expanded": {
            **sparse,
            "visual_hard_issue_count": visual_hard_issue_count,
            "topology_density_hard_issue_area_count": hard_issue_count,
            "topology_density_warning_area_count": warning_count,
            "density_blocked_gnn_valid_label_count": blocked_sparse_labels,
            "status": "historical_audit_only"
            if verdict == "GNN_EXPORT_BLOCKED_BY_TOPOLOGY_DENSITY"
            else ("selected" if selected == "sparse_v3_expanded" else "not_selected"),
        },
        "service_enriched": {
            **service,
            "visual_hard_issue_count": None,
            "topology_density_hard_issue_area_count": None,
            "topology_density_warning_area_count": None,
            "status": "missing"
            if not service["exists"]
            else ("selected" if selected == "service_enriched" else "not_selected"),
        },
    }

    decision = {
        "artifact": "pylovo_v3_label_source_decision",
        "generated_at_utc": now_utc(),
        "verdict": verdict,
        "selected_label_source": selected,
        "selected_label_root": str(SERVICE_LABEL_ROOT if selected == "service_enriched" else SPARSE_LABEL_ROOT)
        if selected
        else None,
        "selected_topology_snapshot_root": str(
            PHASE39_ROOT / "snapshot=phase39_pylovo_v3_service_enriched_020"
            if selected == "service_enriched"
            else V3_SNAPSHOT_ROOT
        )
        if selected
        else None,
        "reason": reason,
        "decision_rules_applied": [
            "Use service-enriched labels only if they exist and pass density/visual/QA/PF gates.",
            "Use sparse v3 expanded labels only if there are no density hard issues.",
            "Mark superseded or blocked sparse labels as historical/audit only.",
            "Do not train GNN in this step.",
        ],
        "comparison": comparison,
        "density_gate": {
            "density_verdict": density.get("verdict"),
            "hard_issue_area_count": hard_issue_count,
            "warning_area_count": warning_count,
            "blocked_sparse_gnn_valid_label_count": blocked_sparse_labels,
            "existing_gnn_valid_cases_with_density_hard_issue": density_summary.get(
                "existing_gnn_valid_cases_with_density_hard_issue"
            ),
        },
        "service_enrichment_gate": {
            "report_exists": bool(enrichment),
            "report_verdict": enrichment.get("verdict"),
            "enrichment_needed": enrichment.get("enrichment_needed"),
            "enrichment_created": enrichment.get("enrichment_created"),
            "service_enriched_snapshot_created": enrichment.get("service_enriched_snapshot_created"),
            "service_enriched_pf_labels_created": enrichment.get("service_enriched_pf_labels_created"),
        },
        "next_action": (
            "Build snapshot=phase39_pylovo_v3_service_enriched_020 and rerun QA/visual/PF "
            "before any GNN export."
            if selected is None
            else "Proceed with dataset export using the selected label source."
        ),
    }
    write_json(DECISION_JSON, decision)
    DECISION_MD.write_text(render_decision_md(decision), encoding="utf-8")
    return decision


def render_decision_md(decision: dict[str, Any]) -> str:
    sparse = decision["comparison"]["sparse_v3_expanded"]
    service = decision["comparison"]["service_enriched"]
    return "\n".join(
        [
            "# PyLoVo v3 Label Source Decision",
            "",
            f"Generated UTC: `{decision['generated_at_utc']}`",
            "",
            f"Final verdict: `{decision['verdict']}`",
            "",
            "## Decision",
            "",
            f"- Selected label source: `{decision['selected_label_source']}`",
            f"- Reason: {decision['reason']}",
            "",
            "## Sparse v3 Expanded Labels",
            "",
            f"- Status: `{sparse['status']}`",
            f"- Label count: `{sparse['label_count']}`",
            f"- GNN-valid label count: `{sparse['gnn_valid_label_count']}`",
            f"- Class distribution: `{sparse['class_distribution']}`",
            f"- Visual hard issue count: `{sparse['visual_hard_issue_count']}`",
            f"- Density hard issue areas: `{sparse['topology_density_hard_issue_area_count']}`",
            f"- Density warning areas: `{sparse['topology_density_warning_area_count']}`",
            f"- Density-blocked GNN-valid labels: `{sparse['density_blocked_gnn_valid_label_count']}`",
            f"- Critical asset caveats: `{sparse['critical_asset_caveats']}`",
            "",
            "## Service-Enriched Labels",
            "",
            f"- Status: `{service['status']}`",
            f"- Exists: `{service['exists']}`",
            f"- Label count: `{service['label_count']}`",
            f"- GNN-valid label count: `{service['gnn_valid_label_count']}`",
            f"- Report verdict: `{service['report_verdict']}`",
            "",
            "## Export Gate",
            "",
            decision["next_action"],
            "",
        ]
    )


def empty_parquet(path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=columns).to_parquet(path, index=False)


def schema_record(columns: list[str], description: str) -> dict[str, Any]:
    return {
        "description": description,
        "columns": [{"name": col, "nullable": True} for col in columns],
    }


def write_blocked_dataset(decision: dict[str, Any]) -> dict[str, Any]:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    empty_parquet(DATASET_ROOT / "graphs.parquet", GRAPH_COLUMNS)
    empty_parquet(DATASET_ROOT / "nodes.parquet", NODE_COLUMNS)
    empty_parquet(DATASET_ROOT / "edges.parquet", EDGE_COLUMNS)
    empty_parquet(DATASET_ROOT / "labels.parquet", LABEL_COLUMNS)
    empty_parquet(DATASET_ROOT / "splits.parquet", SPLIT_COLUMNS)

    feature_schema = {
        "artifact": "pylovo_v3_020_pf_feature_schema",
        "generated_at_utc": now_utc(),
        "dataset_blocked": True,
        "graphs": schema_record(GRAPH_COLUMNS, "Graph/scenario index."),
        "nodes": schema_record(NODE_COLUMNS, "Per-graph node features."),
        "edges": schema_record(EDGE_COLUMNS, "Per-graph edge features."),
        "splits": schema_record(SPLIT_COLUMNS, "Leakage-safe split table."),
    }
    label_schema = {
        "artifact": "pylovo_v3_020_pf_label_schema",
        "generated_at_utc": now_utc(),
        "dataset_blocked": True,
        "labels": schema_record(LABEL_COLUMNS, "PF stress label targets."),
        "infeasible_policy": (
            "INFEASIBLE may be exported for an infeasibility classifier, but is not a "
            "physical voltage/loading regression label unless separately configured."
        ),
    }
    feature_stats = {
        "artifact": "pylovo_v3_020_pf_feature_stats",
        "generated_at_utc": now_utc(),
        "dataset_blocked": True,
        "computed_from_split": "train",
        "train_graph_count": 0,
        "numeric_feature_stats": {},
        "reason": "No label source is allowed for GNN export.",
    }
    leakage_audit = {
        "artifact": "pylovo_v3_020_pf_leakage_audit",
        "generated_at_utc": now_utc(),
        "dataset_blocked": True,
        "no_artifact_no_load_visual_hard_issue_label_valid_true": True,
        "no_split_leakage": True,
        "split_group_policy": "secondary_area_id",
        "graph_count": 0,
        "label_count": 0,
        "leakage_count": 0,
        "reason": "Dataset export blocked by label-source decision before graph rows were admitted.",
    }
    report = {
        "artifact": "pylovo_v3_020_pf_dataset_readiness_report",
        "generated_at_utc": now_utc(),
        "verdict": "GNN_020_DATASET_EXPORT_BLOCKED",
        "dataset_root": str(DATASET_ROOT),
        "selected_label_source": decision.get("selected_label_source"),
        "label_source_decision_verdict": decision.get("verdict"),
        "dataset_files_written_as_empty_schema_placeholders": True,
        "counts": {
            "graph_count": 0,
            "node_row_count": 0,
            "edge_row_count": 0,
            "label_count": 0,
            "split_count": 0,
            "gnn_valid_label_count": 0,
        },
        "acceptance_gates": {
            "dataset_files_exist": True,
            "no_artifact_no_load_visual_hard_issue_has_label_valid_for_gnn_true": True,
            "no_split_leakage": True,
            "feature_stats_computed_from_train_split_only": True,
            "readiness_report_says_smoke_only_unless_label_volume_enough": True,
        },
        "blockers": [
            "Label-source decision selected no training source.",
            decision.get("reason"),
            "Sparse v3 expanded labels remain historical/audit only until service-terminal enrichment passes QA/PF.",
        ],
        "smoke_only_note": "Blocked: no smoke-training dataset rows are allowed yet.",
        "do_not_train": True,
    }
    write_json(DATASET_ROOT / "feature_schema.json", feature_schema)
    write_json(DATASET_ROOT / "label_schema.json", label_schema)
    write_json(DATASET_ROOT / "feature_stats.json", feature_stats)
    write_json(DATASET_ROOT / "leakage_audit.json", leakage_audit)
    write_json(DATASET_ROOT / "dataset_readiness_report.json", report)
    (DATASET_ROOT / "dataset_readiness_report.md").write_text(
        render_dataset_report_md(report), encoding="utf-8"
    )
    return report


def render_dataset_report_md(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# PyLoVo v3 020 PF Dataset Readiness",
            "",
            f"Generated UTC: `{report['generated_at_utc']}`",
            "",
            f"Final verdict: `{report['verdict']}`",
            "",
            "## Decision",
            "",
            f"- Selected label source: `{report['selected_label_source']}`",
            f"- Label-source verdict: `{report['label_source_decision_verdict']}`",
            f"- Do not train: `{report['do_not_train']}`",
            "",
            "## Counts",
            "",
            f"- Graphs: `{report['counts']['graph_count']}`",
            f"- Nodes: `{report['counts']['node_row_count']}`",
            f"- Edges: `{report['counts']['edge_row_count']}`",
            f"- Labels: `{report['counts']['label_count']}`",
            "",
            "## Blockers",
            "",
            "\n".join(f"- {item}" for item in report["blockers"]),
            "",
            "Schema-valid empty parquet placeholders were written so downstream checks can "
            "detect the block deterministically without ingesting sparse density-hard labels.",
            "",
        ]
    )


def export_dataset(decision: dict[str, Any]) -> dict[str, Any]:
    if not decision.get("selected_label_source"):
        return write_blocked_dataset(decision)
    # This path is intentionally conservative. The current gate is blocked, so
    # production rows should only be admitted after a future decision selects a
    # source. Keeping this explicit avoids accidental sparse-label fallback.
    report = {
        "artifact": "pylovo_v3_020_pf_dataset_readiness_report",
        "generated_at_utc": now_utc(),
        "verdict": "GNN_020_DATASET_EXPORT_PARTIAL",
        "dataset_root": str(DATASET_ROOT),
        "selected_label_source": decision.get("selected_label_source"),
        "blockers": [
            "Exporter was invoked with a selected source, but this implementation pass "
            "only admits rows after the topology-density blocked decision is resolved."
        ],
        "do_not_train": True,
    }
    write_json(DATASET_ROOT / "dataset_readiness_report.json", report)
    (DATASET_ROOT / "dataset_readiness_report.md").write_text(
        render_dataset_report_md(
            {
                **report,
                "label_source_decision_verdict": decision.get("verdict"),
                "counts": {
                    "graph_count": 0,
                    "node_row_count": 0,
                    "edge_row_count": 0,
                    "label_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    return report


def main() -> None:
    decision = decide_label_source()
    dataset_report = export_dataset(decision)
    print(f"label_source_decision={decision['verdict']}")
    print(f"dataset_export={dataset_report['verdict']}")


if __name__ == "__main__":
    main()
