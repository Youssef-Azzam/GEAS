from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from implementation_root.surrogate.pf_opf_v2.class_policy import CLASS_POLICY_VERSION, stamp_class_policy

from .config import DEFAULT_PROJECT_ROOT, StandardsConfig
from .reports import markdown_table, write_report


@dataclass(frozen=True)
class ScenarioQAResult:
    status: str
    hard_reasons: tuple[str, ...] = field(default_factory=tuple)
    soft_reasons: tuple[str, ...] = field(default_factory=tuple)
    metrics: dict[str, float | str | bool | None] = field(default_factory=dict)

    @property
    def is_training_eligible(self) -> bool:
        return self.status == "pass"

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["is_training_eligible"] = self.is_training_eligible
        return record


def finite_float(value: object, default: float | None = None) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(out):
        return default
    return out


def coerce_bool(value: object, default: bool = True) -> bool:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "pass", "passed"}:
        return True
    if text in {"false", "0", "no", "n", "fail", "failed"}:
        return False
    return default


def compute_operator_severity(
    v_min_pu: float | None,
    v_max_pu: float | None,
    max_line_loading_percent: float | None,
    max_trafo_loading_percent: float | None = None,
    pf_converged: bool = True,
    standards: StandardsConfig | None = None,
) -> float:
    """Return bounded 0-100 operator severity from physical margins.

    This replaces unbounded raw stress values in dashboards.  It is deliberately
    monotonic but capped, so a broken input cannot display a meaningless 41,000.
    """

    cfg = standards or StandardsConfig()
    if not pf_converged:
        return 100.0

    components: list[float] = []
    if v_min_pu is not None:
        components.append(max(0.0, (cfg.conservative_min_pu - v_min_pu) / 0.10) * 100.0)
        components.append(max(0.0, (cfg.esqcr_min_pu - v_min_pu) / 0.14) * 100.0)
    if v_max_pu is not None:
        components.append(max(0.0, (v_max_pu - cfg.conservative_max_pu) / 0.10) * 100.0)
        components.append(max(0.0, (v_max_pu - cfg.esqcr_max_pu) / 0.10) * 100.0)
    for loading in (max_line_loading_percent, max_trafo_loading_percent):
        if loading is None:
            continue
        if loading <= cfg.thermal_warning_percent:
            components.append(0.0)
        else:
            components.append((loading - cfg.thermal_warning_percent) / 1.5)

    if not components:
        return 0.0
    return float(max(0.0, min(100.0, max(components))))


def evaluate_pf_row(row: dict[str, Any], standards: StandardsConfig | None = None) -> ScenarioQAResult:
    cfg = standards or StandardsConfig()
    hard: list[str] = []
    soft: list[str] = []

    pf_converged = coerce_bool(row.get("pf_converged", True), default=True)
    label_valid = coerce_bool(row.get("label_valid_for_gnn", True), default=True)
    v_min = finite_float(row.get("v_min_pu"))
    v_max = finite_float(row.get("v_max_pu"))
    max_line = finite_float(row.get("max_line_loading_percent"))
    max_trafo = finite_float(row.get("max_trafo_loading_percent"))
    raw_stress = finite_float(row.get("stress_score") or row.get("raw_stress_score"))

    if not row.get("graph_id") and not row.get("scenario_id"):
        hard.append("missing_graph_or_scenario_id")
    if not row.get("secondary_area_id"):
        hard.append("missing_secondary_area_id")
    if not pf_converged:
        hard.append("pf_not_converged")
    if not label_valid:
        hard.append("label_invalid_for_gnn")
    if v_min is None or v_max is None:
        hard.append("missing_voltage_target")
    else:
        if v_min < cfg.hard_training_min_voltage_pu:
            hard.append("v_min_below_hard_training_floor")
        elif v_min < cfg.conservative_min_pu:
            soft.append("v_min_below_conservative_limit")
        if v_max > cfg.hard_training_max_voltage_pu:
            hard.append("v_max_above_hard_training_ceiling")
        elif v_max > cfg.conservative_max_pu:
            soft.append("v_max_above_conservative_limit")
    for name, loading in (
        ("line", max_line),
        ("trafo", max_trafo),
    ):
        if loading is None:
            continue
        if loading < 0:
            hard.append(f"{name}_loading_negative")
        elif loading > cfg.hard_training_max_loading_percent:
            hard.append(f"{name}_loading_above_hard_training_ceiling")
        elif loading > cfg.thermal_limit_percent:
            soft.append(f"{name}_loading_above_thermal_limit")
    if raw_stress is not None and raw_stress > cfg.hard_training_max_raw_stress:
        hard.append("raw_stress_above_hard_training_ceiling")

    severity = compute_operator_severity(v_min, v_max, max_line, max_trafo, pf_converged, cfg)
    status = "fail" if hard else "pass"
    return ScenarioQAResult(
        status=status,
        hard_reasons=tuple(hard),
        soft_reasons=tuple(soft),
        metrics={
            "v_min_pu": v_min,
            "v_max_pu": v_max,
            "max_line_loading_percent": max_line,
            "max_trafo_loading_percent": max_trafo,
            "operator_severity_0_100": severity,
            "pf_converged": pf_converged,
        },
    )


def discover_solver_label_roots(
    solver_root: Path | str | None = None,
    root_name_filter: str | None = None,
    max_roots: int | None = None,
) -> list[Path]:
    root = Path(solver_root) if solver_root is not None else DEFAULT_PROJECT_ROOT / "implementation_root" / "solver"
    if not root.exists():
        return []
    label_paths = sorted(root.rglob("labels.parquet"))
    roots = [path.parent for path in label_paths]
    if root_name_filter:
        roots = [path for path in roots if root_name_filter in path.name or root_name_filter in str(path)]
    if max_roots is not None:
        roots = roots[:max_roots]
    return roots


def build_qa_gate_rows(
    solver_root: Path | str | None = None,
    root_name_filter: str | None = None,
    max_roots: int | None = None,
    standards: StandardsConfig | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label_root in discover_solver_label_roots(solver_root, root_name_filter, max_roots):
        rows.extend(_qa_rows_for_label_root(label_root, standards=standards))
    if not rows:
        return pd.DataFrame(columns=_qa_row_columns())
    return pd.DataFrame(rows)


def write_qa_gate_outputs(
    solver_root: Path | str | None = None,
    report_root: Path | str | None = None,
    root_name_filter: str | None = None,
    max_roots: int | None = None,
    standards: StandardsConfig | None = None,
) -> dict[str, Path]:
    report_root = (
        Path(report_root)
        if report_root is not None
        else DEFAULT_PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    )
    report_root.mkdir(parents=True, exist_ok=True)
    qa_rows = build_qa_gate_rows(
        solver_root=solver_root,
        root_name_filter=root_name_filter,
        max_roots=max_roots,
        standards=standards,
    )
    outputs = {
        "qa_gate_rows": report_root / "qa_gate_rows.parquet",
        "qa_gate_report": report_root / "qa_gate_report.md",
    }
    qa_rows.to_parquet(outputs["qa_gate_rows"], index=False)
    write_report(outputs["qa_gate_report"], render_qa_gate_report(qa_rows, solver_root, root_name_filter))
    return outputs


def render_qa_gate_report(
    qa_rows: pd.DataFrame,
    solver_root: Path | str | None = None,
    root_name_filter: str | None = None,
) -> str:
    total = len(qa_rows)
    hard = int((qa_rows["qa_status"] == "fail").sum()) if total and "qa_status" in qa_rows else 0
    soft = int((qa_rows["qa_action"] == "retain_with_warning").sum()) if total and "qa_action" in qa_rows else 0
    dqs = _data_quality_score(total, hard, soft)
    verdict = _dqs_verdict(dqs)
    action_counts = _counts_frame(qa_rows, "qa_action")
    hard_reasons = _exploded_reason_counts(qa_rows, "qa_hard_reasons")
    soft_reasons = _exploded_reason_counts(qa_rows, "qa_soft_reasons")
    class_counts = _counts_frame(qa_rows, "primary_class")
    canonical_class_counts = _counts_frame(qa_rows, "primary_class_canonical")
    subclass_counts = _counts_frame(qa_rows, "primary_subclass", max_rows=20)
    root_counts = _counts_frame(qa_rows, "snapshot_root", max_rows=20)
    lines = [
        "# Scenario Factory V3 QA Gate Report",
        "",
        f"**Bottom Line:** DQS {dqs:.1f}/100 - {verdict}.",
        "",
        "This audit quarantines hard failures, keeps soft-warning rows with reasons, and keeps operator severity bounded from 0 to 100.",
        "Critical PF is not full time-slice PF. OPF proxy is not full AC OPF unless implemented as such.",
        "Do not claim hidden UKPN LV cable truth.",
        "",
        "## Scan Scope",
        "",
        f"- Solver root: `{solver_root or DEFAULT_PROJECT_ROOT / 'implementation_root' / 'solver'}`",
        f"- Root filter: `{root_name_filter or '<none>'}`",
        f"- Label rows audited: {total}",
        f"- Hard quarantine rows: {hard}",
        f"- Soft-warning retained rows: {soft}",
        "",
        "## Actions",
        "",
        markdown_table(action_counts),
        "",
        "## Hard Failure Reasons",
        "",
        markdown_table(hard_reasons),
        "",
        "## Soft Warning Reasons",
        "",
        markdown_table(soft_reasons),
        "",
        "## Primary Class Counts",
        "",
        markdown_table(class_counts),
        "",
        "## Canonical Class Counts",
        "",
        markdown_table(canonical_class_counts),
        "",
        "## Canonical Subclass Counts",
        "",
        markdown_table(subclass_counts, max_rows=20),
        "",
        "## Largest Roots By Audited Rows",
        "",
        markdown_table(root_counts),
        "",
        "## How To Act",
        "",
        "1. Exclude `qa_action == quarantine` from training and default dashboard views.",
        "2. Retain `retain_with_warning` rows only with visible warning reasons and operator severity.",
        "3. Use `critical_pf_not_full_timeslice == True` to prevent full daily time-series claims.",
        "4. Investigate repeated hard reasons before scaling generation.",
    ]
    return "\n".join(lines)


def _qa_rows_for_label_root(label_root: Path, standards: StandardsConfig | None = None) -> list[dict[str, Any]]:
    labels_path = label_root / "labels.parquet"
    try:
        labels = pd.read_parquet(labels_path)
    except Exception as exc:
        return [_root_error_row(label_root, labels_path, exc)]
    if labels.empty:
        return [_root_empty_row(label_root, labels_path)]
    labels = stamp_class_policy(labels)

    duplicate_key_count = _duplicate_label_key_count(labels)
    required_file_status = _required_file_status(label_root)
    rows: list[dict[str, Any]] = []
    for row_index, row in labels.reset_index(drop=True).iterrows():
        record = row.to_dict()
        qa = evaluate_pf_row(record, standards=standards)
        metrics = qa.metrics
        soft_reasons = list(qa.soft_reasons)
        hard_reasons = list(qa.hard_reasons)
        if duplicate_key_count:
            hard_reasons.append("duplicate_label_keys_in_root")
        if coerce_bool(record.get("canonical_policy_disagrees", False), default=False):
            soft_reasons.append("canonical_policy_disagrees")
        if coerce_bool(record.get("false_safe_versus_canonical", False), default=False):
            soft_reasons.append("false_safe_versus_canonical")
        for required_name, exists in required_file_status.items():
            if not exists:
                hard_reasons.append(f"missing_required_file:{required_name}")
        status = "fail" if hard_reasons else qa.status
        action = "quarantine" if status == "fail" else "retain_with_warning" if soft_reasons else "retain"
        pf_detail_mode = str(record.get("pf_detail_mode") or record.get("pf_mode_used") or "")
        critical_not_full_timeslice = _is_critical_not_full_timeslice(record, label_root)
        rows.append(
            {
                "snapshot_root": label_root.name,
                "root_path": str(label_root),
                "row_index": int(row_index),
                "scenario_id": str(record.get("scenario_id", "")),
                "graph_id": str(record.get("graph_id", "")),
                "secondary_area_id": str(record.get("secondary_area_id", "")),
                "scenario_suite": str(record.get("scenario_suite") or record.get("scenario_generation_suite") or ""),
                "pf_detail_mode": pf_detail_mode,
                "critical_pf_not_full_timeslice": bool(critical_not_full_timeslice),
                "primary_class": str(record.get("primary_class", "")),
                "primary_class_canonical": str(record.get("primary_class_canonical", "")),
                "primary_subclass": str(record.get("primary_subclass", "")),
                "class_policy_version": str(record.get("class_policy_version", CLASS_POLICY_VERSION)),
                "canonical_policy_disagrees": coerce_bool(record.get("canonical_policy_disagrees", False), default=False),
                "false_safe_versus_canonical": coerce_bool(record.get("false_safe_versus_canonical", False), default=False),
                "regression_eligible": coerce_bool(record.get("regression_eligible", True), default=True),
                "scenario_family": str(record.get("scenario_family", "")),
                "pf_converged": coerce_bool(record.get("pf_converged", True), default=True),
                "label_valid_for_gnn": coerce_bool(record.get("label_valid_for_gnn", True), default=True),
                "v_min_pu": metrics.get("v_min_pu"),
                "v_max_pu": metrics.get("v_max_pu"),
                "max_line_loading_percent": metrics.get("max_line_loading_percent"),
                "max_trafo_loading_percent": metrics.get("max_trafo_loading_percent"),
                "operator_severity_0_100": metrics.get("operator_severity_0_100"),
                "qa_status": status,
                "qa_action": action,
                "qa_hard_reasons": ";".join(dict.fromkeys(hard_reasons)),
                "qa_soft_reasons": ";".join(dict.fromkeys(soft_reasons)),
                "root_duplicate_label_key_count": int(duplicate_key_count),
                "required_file_status_json": json.dumps(required_file_status, sort_keys=True),
                "do_not_claim_hidden_ukpn_lv_cable_truth": True,
            }
        )
    return rows


def _duplicate_label_key_count(labels: pd.DataFrame) -> int:
    if "graph_id" in labels.columns:
        key_cols = ["graph_id"]
    elif "scenario_id" in labels.columns:
        key_cols = ["scenario_id"]
    else:
        return len(labels)
    return int(labels.duplicated(subset=key_cols, keep=False).sum())


def _required_file_status(label_root: Path) -> dict[str, bool]:
    required = {
        "labels.parquet": True,
        "pf_node_labels.parquet": (label_root / "pf_node_labels.parquet").exists(),
        "pf_edge_labels.parquet": (label_root / "pf_edge_labels.parquet").exists(),
    }
    return required


def _is_critical_not_full_timeslice(record: dict[str, Any], label_root: Path) -> bool:
    detail = str(record.get("pf_detail_mode") or "").lower()
    if detail == "critical":
        return True
    if detail in {"sampled", "all"}:
        return False
    text = " ".join(
        [
            str(label_root.name).lower(),
            str(record.get("scenario_suite") or record.get("scenario_generation_suite") or "").lower(),
            str(record.get("critical_time_index") or "").lower(),
        ]
    )
    return "critical" in text or "critical_time_index" in text


def _root_error_row(label_root: Path, labels_path: Path, exc: Exception) -> dict[str, Any]:
    row = {column: None for column in _qa_row_columns()}
    row.update(
        {
            "snapshot_root": label_root.name,
            "root_path": str(label_root),
            "row_index": -1,
            "qa_status": "fail",
            "qa_action": "quarantine",
            "qa_hard_reasons": f"labels_read_error:{type(exc).__name__}:{exc}",
            "required_file_status_json": json.dumps({"labels.parquet": labels_path.exists()}),
            "operator_severity_0_100": 100.0,
            "do_not_claim_hidden_ukpn_lv_cable_truth": True,
        }
    )
    return row


def _root_empty_row(label_root: Path, labels_path: Path) -> dict[str, Any]:
    row = {column: None for column in _qa_row_columns()}
    row.update(
        {
            "snapshot_root": label_root.name,
            "root_path": str(label_root),
            "row_index": -1,
            "qa_status": "fail",
            "qa_action": "quarantine",
            "qa_hard_reasons": "empty_labels_parquet",
            "required_file_status_json": json.dumps({"labels.parquet": labels_path.exists()}),
            "operator_severity_0_100": 100.0,
            "do_not_claim_hidden_ukpn_lv_cable_truth": True,
        }
    )
    return row


def _qa_row_columns() -> list[str]:
    return [
        "snapshot_root",
        "root_path",
        "row_index",
        "scenario_id",
        "graph_id",
        "secondary_area_id",
        "scenario_suite",
        "pf_detail_mode",
        "critical_pf_not_full_timeslice",
        "primary_class",
        "primary_class_canonical",
        "primary_subclass",
        "class_policy_version",
        "canonical_policy_disagrees",
        "false_safe_versus_canonical",
        "regression_eligible",
        "scenario_family",
        "pf_converged",
        "label_valid_for_gnn",
        "v_min_pu",
        "v_max_pu",
        "max_line_loading_percent",
        "max_trafo_loading_percent",
        "operator_severity_0_100",
        "qa_status",
        "qa_action",
        "qa_hard_reasons",
        "qa_soft_reasons",
        "root_duplicate_label_key_count",
        "required_file_status_json",
        "do_not_claim_hidden_ukpn_lv_cable_truth",
    ]


def _counts_frame(frame: pd.DataFrame, column: str, max_rows: int = 50) -> pd.DataFrame:
    if frame.empty or column not in frame:
        return pd.DataFrame(columns=[column, "count"])
    return frame[column].fillna("<null>").astype(str).value_counts().head(max_rows).rename_axis(column).reset_index(name="count")


def _exploded_reason_counts(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if frame.empty or column not in frame:
        return pd.DataFrame(columns=["reason", "count"])
    reasons: list[str] = []
    for value in frame[column].fillna("").astype(str):
        reasons.extend(reason for reason in value.split(";") if reason)
    if not reasons:
        return pd.DataFrame(columns=["reason", "count"])
    return pd.Series(reasons).value_counts().rename_axis("reason").reset_index(name="count")


def _data_quality_score(total: int, hard: int, soft: int) -> float:
    if total <= 0:
        return 0.0
    hard_rate = hard / total
    soft_rate = soft / total
    return float(max(0.0, min(100.0, 100.0 - hard_rate * 70.0 - soft_rate * 20.0)))


def _dqs_verdict(score: float) -> str:
    if score >= 85.0:
        return "production-ready for the audited contract"
    if score >= 65.0:
        return "usable with documented caveats"
    return "remediation required before production use"


def voltage_headroom(v_min_pu: float, v_max_pu: float, standards: StandardsConfig | None = None) -> dict[str, float]:
    cfg = standards or StandardsConfig()
    return {
        "conservative_low_headroom_pu": v_min_pu - cfg.conservative_min_pu,
        "conservative_high_headroom_pu": cfg.conservative_max_pu - v_max_pu,
        "esqcr_low_headroom_pu": v_min_pu - cfg.esqcr_min_pu,
        "esqcr_high_headroom_pu": cfg.esqcr_max_pu - v_max_pu,
    }


def thermal_headroom(
    max_line_loading_percent: float | None,
    max_trafo_loading_percent: float | None,
    standards: StandardsConfig | None = None,
) -> dict[str, float | None]:
    cfg = standards or StandardsConfig()
    return {
        "line_headroom_percent": None if max_line_loading_percent is None else cfg.thermal_limit_percent - max_line_loading_percent,
        "trafo_headroom_percent": None if max_trafo_loading_percent is None else cfg.thermal_limit_percent - max_trafo_loading_percent,
    }
