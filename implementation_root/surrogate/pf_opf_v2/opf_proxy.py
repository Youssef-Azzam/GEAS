from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import OPTIONAL_OPF_FILES
from .features import build_edge_feature_matrix, build_node_feature_matrix
from .graph_build import pyg_available
from .metrics import OPF_PROXY_STATUS_ORDER
from .splits import attach_splits, split_for_area


OPF_PROXY_GRAPH_TARGETS = ["optimal_ev_scale", "ev_curtailment_fraction", "curtailed_ev_kw"]
OPF_PROXY_CONSTRAINT_TARGETS = [
    "post_control_pf_converged",
    "voltage_constraints_satisfied",
    "thermal_constraints_satisfied",
]
OPF_SHIFT_LABEL_FILE = "opf_proxy/opf_proxy_ev_shift_candidate_labels.parquet"


def detect_opf_proxy_roots(label_roots: list[str]) -> pd.DataFrame:
    rows = []
    for root_text in label_roots:
        root = Path(root_text)
        present = [name for name in OPTIONAL_OPF_FILES if (root / name).exists() and (root / name).stat().st_size > 0]
        rows.append(
            {
                "root_path": str(root),
                "opf_proxy_available": len(present) == len(OPTIONAL_OPF_FILES),
                "present_files": present,
                "missing_files": [name for name in OPTIONAL_OPF_FILES if name not in present],
            }
        )
    return pd.DataFrame(rows)


def _pre_control_graph_id(opf_graph_id: str) -> str:
    text = str(opf_graph_id)
    return text[:-11] if text.endswith("__opf_proxy") else text


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if np.isfinite(out) else default


def _bool01(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"true", "1", "yes", "y"} else 0.0
    return 1.0 if bool(value) else 0.0


def _status_index(status: Any) -> int:
    text = str(status)
    if text in OPF_PROXY_STATUS_ORDER:
        return OPF_PROXY_STATUS_ORDER.index(text)
    return OPF_PROXY_STATUS_ORDER.index("infeasible_even_without_controllable_ev")


def _source_version(root: Path) -> str:
    text = str(root).lower()
    if "v3" in text:
        return "v3"
    if "v2" in text:
        return "v2"
    return "unknown"


def _load_required_parquet(root: Path, name: str) -> pd.DataFrame:
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required OPF proxy input: {path}")
    return pd.read_parquet(path)


def _require_nested_opf_contract(root: Path) -> None:
    missing = [name for name in OPTIONAL_OPF_FILES if not (root / name).exists() or (root / name).stat().st_size <= 0]
    if missing:
        raise FileNotFoundError(f"Missing nested OPF proxy contract files under {root}: {missing}")


def _merge_missing_columns(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    add_cols = ["graph_id"] + [col for col in right.columns if col != "graph_id" and col not in left.columns]
    if len(add_cols) <= 1:
        return left
    return left.merge(right[add_cols].drop_duplicates("graph_id"), on="graph_id", how="left")


def _series(df: pd.DataFrame, col: str, default: Any) -> pd.Series:
    return df[col] if col in df else pd.Series(default, index=df.index)


def _prepare_opf_label_frame(root: Path, splits: pd.DataFrame | None, require_valid: bool) -> pd.DataFrame:
    _require_nested_opf_contract(root)
    status = _load_required_parquet(root, "opf_proxy/opf_proxy_solver_status.parquet").copy()
    objective = _load_required_parquet(root, "opf_proxy/opf_proxy_objective_labels.parquet").copy()
    constraints = _load_required_parquet(root, "opf_proxy/opf_proxy_constraint_labels.parquet").copy()
    controls = _load_required_parquet(root, "opf_proxy/opf_proxy_control_labels.parquet").copy()
    opf_labels = status.copy()
    opf_labels = _merge_missing_columns(opf_labels, objective)
    opf_labels = _merge_missing_columns(opf_labels, constraints)
    if not controls.empty:
        for col in ["original_ev_p_kw", "curtailed_kw", "served_fraction"]:
            if col not in controls:
                controls[col] = 0.0
        control_agg = controls.groupby("graph_id", as_index=False).agg(
            control_original_ev_kw=("original_ev_p_kw", "sum"),
            control_curtailed_ev_kw=("curtailed_kw", "sum"),
            control_served_fraction=("served_fraction", "mean"),
        )
        opf_labels = _merge_missing_columns(opf_labels, control_agg)
    top_level_path = root / "opf_proxy" / "opf_proxy_labels.parquet"
    if top_level_path.exists() and top_level_path.stat().st_size > 0:
        opf_labels = _merge_missing_columns(opf_labels, pd.read_parquet(top_level_path))
    if "optimal_ev_scale" not in opf_labels:
        served_source = _series(opf_labels, "served_fraction", 0.0)
        if "served_fraction" not in opf_labels and "control_served_fraction" in opf_labels:
            served_source = opf_labels["control_served_fraction"]
        opf_labels["optimal_ev_scale"] = pd.to_numeric(served_source, errors="coerce").fillna(0.0)
    if "curtailed_ev_kw" not in opf_labels:
        opf_labels["curtailed_ev_kw"] = pd.to_numeric(_series(opf_labels, "control_curtailed_ev_kw", 0.0), errors="coerce").fillna(0.0)
    if "ev_curtailment_fraction" not in opf_labels:
        original_kw = pd.to_numeric(_series(opf_labels, "control_original_ev_kw", 0.0), errors="coerce").replace(0, np.nan)
        curtailed_kw = pd.to_numeric(opf_labels["curtailed_ev_kw"], errors="coerce")
        opf_labels["ev_curtailment_fraction"] = (curtailed_kw / original_kw).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "opf_proxy_valid_for_training" not in opf_labels:
        status_ok = opf_labels.get("opf_proxy_status", pd.Series("", index=opf_labels.index)).astype(str).isin(
            {"already_safe", "optimal_ev_scale_found"}
        )
        constraints_ok = pd.Series(True, index=opf_labels.index)
        for col in OPF_PROXY_CONSTRAINT_TARGETS:
            constraints_ok = constraints_ok & opf_labels.get(col, pd.Series(False, index=opf_labels.index)).fillna(False).astype(bool)
        opf_labels["opf_proxy_valid_for_training"] = status_ok & constraints_ok
    if require_valid:
        valid = opf_labels.get("opf_proxy_valid_for_training", pd.Series(False, index=opf_labels.index))
        opf_labels = opf_labels[valid.fillna(False).astype(bool)].copy()
    if opf_labels.empty:
        return opf_labels
    opf_labels["pre_control_graph_id"] = opf_labels["graph_id"].astype(str).map(_pre_control_graph_id)
    if splits is not None and not splits.empty:
        opf_labels = opf_labels.drop(columns=["split"], errors="ignore")
        opf_labels = attach_splits(opf_labels, splits)
    else:
        opf_labels["split"] = opf_labels["secondary_area_id"].astype(str).map(split_for_area)
    return opf_labels


def build_opf_proxy_graphs_from_root(
    solver_root: str | Path,
    splits: pd.DataFrame | None = None,
    *,
    max_graphs: int | None = None,
    require_valid: bool = True,
) -> tuple[list[Any], dict[str, Any]]:
    """Build PyG graphs for the existing OPF curtailment/served-fraction contract."""
    available, reason = pyg_available()
    if not available:
        return [], {"built": False, "skip_reason": reason or "torch_geometric unavailable"}

    import torch
    from torch_geometric.data import Data

    root = Path(solver_root)
    opf_labels = _prepare_opf_label_frame(root, splits, require_valid)
    if max_graphs is not None:
        opf_labels = opf_labels.head(int(max_graphs)).copy()
    if opf_labels.empty:
        return [], {"built": False, "root": str(root), "skip_reason": "no OPF labels accepted for training"}

    pre_graph_ids = set(opf_labels["pre_control_graph_id"].astype(str))
    nodes = pd.read_parquet(root / "pf_node_labels.parquet")
    edges = pd.read_parquet(root / "pf_edge_labels.parquet")
    nodes = nodes[nodes["graph_id"].astype(str).isin(pre_graph_ids)].copy()
    edges = edges[edges["graph_id"].astype(str).isin(pre_graph_ids)].copy()
    controls = _load_required_parquet(root, "opf_proxy/opf_proxy_control_labels.parquet")

    node_features_all, node_cols = build_node_feature_matrix(nodes)
    edge_features_all, edge_cols = build_edge_feature_matrix(edges)
    nodes_work = pd.concat(
        [nodes[["graph_id", "node_id"]].reset_index(drop=True), node_features_all.reset_index(drop=True)],
        axis=1,
    )
    edges_work = pd.concat(
        [
            edges[["graph_id", "edge_id", "from_node_id", "to_node_id"]].reset_index(drop=True),
            edge_features_all.reset_index(drop=True),
        ],
        axis=1,
    )

    graphs: list[Any] = []
    skipped = 0
    control_groups = {str(key): part.copy() for key, part in controls.groupby(controls["graph_id"].astype(str))}
    for row in opf_labels.to_dict("records"):
        opf_graph_id = str(row["graph_id"])
        pre_graph_id = str(row["pre_control_graph_id"])
        node_part = nodes_work[nodes_work["graph_id"].astype(str).eq(pre_graph_id)].copy()
        edge_part = edges_work[edges_work["graph_id"].astype(str).eq(pre_graph_id)].copy()
        if node_part.empty or edge_part.empty:
            skipped += 1
            continue

        node_index = {node_id: idx for idx, node_id in enumerate(node_part["node_id"].astype(str).tolist())}
        src = edge_part["from_node_id"].astype(str).map(node_index)
        dst = edge_part["to_node_id"].astype(str).map(node_index)
        edge_mask = (src.notna() & dst.notna()).to_numpy(dtype=bool)
        if int(edge_mask.sum()) == 0:
            skipped += 1
            continue

        edge_index_np = np.vstack([src.iloc[edge_mask].astype(int).to_numpy(), dst.iloc[edge_mask].astype(int).to_numpy()])
        edge_index = torch.tensor(edge_index_np, dtype=torch.long)
        edge_index = torch.cat([edge_index, torch.stack([edge_index[1], edge_index[0]], dim=0)], dim=1)
        edge_attr_np = edge_part.iloc[edge_mask][edge_cols].to_numpy(dtype=np.float32)
        edge_attr = torch.tensor(np.concatenate([edge_attr_np, edge_attr_np], axis=0), dtype=torch.float32)
        x = torch.tensor(node_part[node_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

        node_served = torch.zeros((x.size(0), 1), dtype=torch.float32)
        node_mask = torch.zeros((x.size(0), 1), dtype=torch.bool)
        control_part = control_groups.get(opf_graph_id, pd.DataFrame())
        if not control_part.empty:
            for control in control_part.to_dict("records"):
                terminal_id = str(control.get("controllable_terminal_id", ""))
                if terminal_id not in node_index:
                    continue
                idx = node_index[terminal_id]
                node_served[idx, 0] = _safe_float(control.get("served_fraction"), _safe_float(row.get("optimal_ev_scale"), 1.0))
                node_mask[idx, 0] = True

        y_graph = torch.tensor(
            [[_safe_float(row[col]) for col in OPF_PROXY_GRAPH_TARGETS]],
            dtype=torch.float32,
        )
        y_constraints = torch.tensor(
            [[_bool01(row.get(col)) for col in OPF_PROXY_CONSTRAINT_TARGETS]],
            dtype=torch.float32,
        )
        y_status = torch.tensor([_status_index(row.get("opf_proxy_status"))], dtype=torch.long)
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_opf_graph=y_graph,
            y_opf_constraints=y_constraints,
            y_opf_status=y_status,
            y_opf_node_served_fraction=node_served,
            y_opf_node_mask=node_mask,
        )
        data.graph_id = opf_graph_id
        data.pre_control_graph_id = pre_graph_id
        data.scenario_id = str(row.get("scenario_id", ""))
        data.secondary_area_id = str(row.get("secondary_area_id", ""))
        data.scenario_family = str(row.get("scenario_family", ""))
        data.split = str(row.get("split", "unknown"))
        data.source_root = str(root)
        data.source_version = _source_version(root)
        data.opf_proxy_status = str(row.get("opf_proxy_status", ""))
        data.node_feature_columns = node_cols
        data.edge_feature_columns = edge_cols
        graphs.append(data)

    report = {
        "built": bool(graphs),
        "root": str(root),
        "graph_count": int(len(graphs)),
        "skipped_graph_count": int(skipped),
        "accepted_label_count": int(len(opf_labels)),
        "status_counts": opf_labels.get("opf_proxy_status", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "split_counts": opf_labels.get("split", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "node_feature_count": int(len(node_cols)),
        "edge_feature_count": int(len(edge_cols)),
        "node_feature_columns": node_cols,
        "edge_feature_columns": edge_cols,
    }
    return graphs, report


def build_opf_proxy_graphs_from_roots(
    root_paths: list[str | Path],
    splits: pd.DataFrame | None = None,
    *,
    max_graphs: int | None = None,
    require_valid: bool = True,
) -> tuple[list[Any], dict[str, Any]]:
    graphs: list[Any] = []
    root_reports: list[dict[str, Any]] = []
    remaining = max_graphs
    for root in root_paths:
        if remaining is not None and remaining <= 0:
            break
        built, report = build_opf_proxy_graphs_from_root(root, splits, max_graphs=remaining, require_valid=require_valid)
        graphs.extend(built)
        root_reports.append(report)
        if remaining is not None:
            remaining -= len(built)
    return graphs, {
        "built": bool(graphs),
        "graph_count": int(len(graphs)),
        "root_count_requested": int(len(root_paths)),
        "root_count_processed": int(len(root_reports)),
        "root_reports": root_reports,
    }


def _ev_rows(injections: pd.DataFrame) -> pd.DataFrame:
    mask = pd.Series(False, index=injections.index)
    if "injection_type" in injections:
        mask = mask | injections["injection_type"].astype(str).str.lower().str.contains("ev", na=False)
    if "synthetic_ev_session" in injections:
        mask = mask | injections["synthetic_ev_session"].fillna(False).astype(bool)
    return injections[mask].copy()


def _label_lookup(labels: pd.DataFrame) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if labels.empty or not {"scenario_id", "critical_time_index"}.issubset(labels.columns):
        return out
    for row in labels.to_dict("records"):
        out[(str(row.get("scenario_id")), int(_safe_float(row.get("critical_time_index"), 0.0)))] = row
    return out


def generate_ev_shift_candidate_labels(
    scenario_root: str | Path,
    pf_label_root: str | Path,
    output_root: str | Path | None = None,
    *,
    max_shift_steps: int = 4,
    duration_hours: float = 0.5,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create time-granular EV shift candidate labels from existing time-series data.

    This contract records candidate terminal/time-slot allocations. Feasibility
    flags are evidence from the existing PF label at the candidate time; a final
    OPF shifting dataset still needs a shifted-load PF rerun before acceptance.
    """
    scenario_root = Path(scenario_root)
    pf_label_root = Path(pf_label_root)
    injections = _load_required_parquet(scenario_root, "injection_timeseries.parquet")
    labels = _load_required_parquet(pf_label_root, "labels.parquet")
    ev = _ev_rows(injections)
    if ev.empty:
        empty = pd.DataFrame()
        return empty, {"built": False, "skip_reason": "no EV injections found", "scenario_root": str(scenario_root)}

    labels_by_time = _label_lookup(labels)
    rows: list[dict[str, Any]] = []
    time_by_scenario = {
        str(scenario_id): sorted(part["time_index"].dropna().astype(int).unique().tolist())
        for scenario_id, part in injections.groupby(injections["scenario_id"].astype(str))
    }
    for row in ev.to_dict("records"):
        scenario_id = str(row.get("scenario_id", ""))
        original_time = int(_safe_float(row.get("time_index"), 0.0))
        times = time_by_scenario.get(scenario_id, [])
        original_ev_kw = max(_safe_float(row.get("p_kw")), 0.0)
        if original_ev_kw <= 0:
            continue
        candidates = [time for time in times if abs(time - original_time) <= max_shift_steps]
        for candidate_time in candidates:
            shift = int(candidate_time - original_time)
            label = labels_by_time.get((scenario_id, candidate_time), {})
            pf_converged = _bool01(label.get("pf_converged", False))
            v_min = _safe_float(label.get("v_min_pu"), np.nan)
            v_max = _safe_float(label.get("v_max_pu"), np.nan)
            line_loading = _safe_float(label.get("max_line_loading_percent"), np.nan)
            trafo_loading = _safe_float(label.get("max_trafo_loading_percent"), np.nan)
            voltage_ok = float(np.isfinite(v_min) and np.isfinite(v_max) and v_min >= 0.95 and v_max <= 1.05)
            thermal_ok = float(
                np.isfinite(line_loading)
                and np.isfinite(trafo_loading)
                and line_loading <= 100.0
                and trafo_loading <= 100.0
            )
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "secondary_area_id": str(row.get("secondary_area_id", "")),
                    "controllable_terminal_id": str(row.get("electrical_node_id", "")),
                    "original_time_index": original_time,
                    "candidate_time_index": int(candidate_time),
                    "original_ev_p_kw": float(original_ev_kw),
                    "optimized_ev_p_kw": float(original_ev_kw),
                    "shift_delta_steps": shift,
                    "served_energy_kwh": float(original_ev_kw * duration_hours),
                    "unserved_energy_kwh": 0.0,
                    "post_shift_pf_converged": bool(pf_converged),
                    "post_shift_voltage_constraints_satisfied": bool(voltage_ok),
                    "post_shift_thermal_constraints_satisfied": bool(thermal_ok),
                    "post_shift_feasible": bool(pf_converged and voltage_ok and thermal_ok),
                    "post_shift_pf_validated": bool(label),
                    "label_contract_version": "opf_ev_shift_candidate_v1",
                    "validation_caveat": "candidate-time PF state; rerun shifted PF for final shift feasibility",
                }
            )
            if max_rows is not None and len(rows) >= int(max_rows):
                break
        if max_rows is not None and len(rows) >= int(max_rows):
            break

    out = pd.DataFrame(rows)
    if output_root is not None and not out.empty:
        path = Path(output_root) / OPF_SHIFT_LABEL_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
    return out, {
        "built": bool(not out.empty),
        "scenario_root": str(scenario_root),
        "pf_label_root": str(pf_label_root),
        "row_count": int(len(out)),
        "unique_scenarios": int(out["scenario_id"].nunique()) if not out.empty else 0,
        "unique_terminals": int(out["controllable_terminal_id"].nunique()) if not out.empty else 0,
        "max_shift_steps": int(max_shift_steps),
        "duration_hours": float(duration_hours),
        "output_file": str(Path(output_root) / OPF_SHIFT_LABEL_FILE) if output_root is not None and not out.empty else None,
    }
