"""Power-flow labels for the PyLoVo/UPRN/SimBench 5-area pilot."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.solver.stress_score import compute_timestep_stress
from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_builder import _edge_downstream_metrics
from implementation_root.surrogate.pf_opf_v2.class_policy import CLASS_POLICY_VERSION, stamp_class_policy
from implementation_root.scenario_factory.v3.pf_modes import is_sampled_pf_mode, sampled_pf_step_count
from implementation_root.scenario_factory.v3.canary_balance import write_canary_balance_artifacts
TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=pylovo_backbone_uprn_simbench_5area_001"
)
SCENARIO_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "scenario_factory"
    / "snapshot=pylovo_backbone_uprn_simbench_scenarios_5area_001"
)
LABEL_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "solver"
    / "snapshot=pylovo_backbone_uprn_simbench_pf_labels_5area_001"
)
REPORTS = REPO_ROOT / "implementation_root" / "reports"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m"


def _progress_log(message: str) -> None:
    try:
        print(f"[pf_labels][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)
    except OSError:
        pass


def _eta_text(start: float, completed: int, total: int) -> str:
    if completed <= 0 or total <= 0:
        return "eta unknown"
    elapsed = time.perf_counter() - start
    avg = elapsed / completed
    remaining = avg * max(total - completed, 0)
    return f"elapsed {_format_duration(elapsed)}, avg {_format_duration(avg)}/PF, eta {_format_duration(remaining)}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _build_net(area_nodes: pd.DataFrame, area_edges: pd.DataFrame, source_vm_pu: float = 1.0) -> tuple[Any, dict[str, int]]:
    import pandapower as pp

    net = pp.create_empty_network()
    bus_by_node: dict[str, int] = {}
    for _, node in area_nodes.iterrows():
        bus_by_node[str(node["electrical_node_id"])] = pp.create_bus(
            net,
            vn_kv=0.4,
            name=str(node["electrical_node_id"]),
            geodata=(_safe_float(node.get("x")), _safe_float(node.get("y"))),
        )
    root = area_nodes[area_nodes["node_type"].astype(str).eq("transformer")]
    root_id = str(root.iloc[0]["electrical_node_id"]) if not root.empty else str(area_nodes.iloc[0]["electrical_node_id"])
    pp.create_ext_grid(net, bus=bus_by_node[root_id], vm_pu=source_vm_pu)
    for _, edge in area_edges.iterrows():
        from_id = str(edge["from_node_id"])
        to_id = str(edge["to_node_id"])
        if from_id not in bus_by_node or to_id not in bus_by_node:
            continue
        pp.create_line_from_parameters(
            net,
            from_bus=bus_by_node[from_id],
            to_bus=bus_by_node[to_id],
            length_km=max(_safe_float(edge.get("length_km")), 0.001),
            r_ohm_per_km=max(_safe_float(edge.get("r_ohm_per_km")), 0.001),
            x_ohm_per_km=max(_safe_float(edge.get("x_ohm_per_km")), 0.001),
            c_nf_per_km=0.0,
            max_i_ka=max(_safe_float(edge.get("max_i_ka")), 0.01),
            name=str(edge["electrical_edge_id"]),
        )
    return net, bus_by_node


PF_NODE_LABEL_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "area_offset",
    "shard_id",
    "worker_id",
    "time_index",
    "is_critical_time",
    "critical_time_index",
    "critical_reason",
    "selected_time_policy",
    "selected_time_reason",
    "pf_dataset_view",
    "pf_mode_used",
    "source_vm_pu",
    "node_id",
    "pandapower_bus_id",
    "node_type",
    "feeder_id",
    "depth_to_root",
    "path_r_ohm_to_root",
    "path_x_ohm_to_root",
    "base_p_kw",
    "base_q_kvar",
    "ev_p_kw",
    "ev_q_kvar",
    "total_p_kw",
    "total_q_kvar",
    "vm_pu",
    "va_degree",
    "voltage_low_violation",
    "voltage_high_violation",
    "label_valid_for_gnn",
    "invalid_reason",
]

PF_EDGE_LABEL_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "area_offset",
    "shard_id",
    "worker_id",
    "time_index",
    "is_critical_time",
    "critical_time_index",
    "critical_reason",
    "selected_time_policy",
    "selected_time_reason",
    "pf_dataset_view",
    "pf_mode_used",
    "source_vm_pu",
    "edge_id",
    "from_node_id",
    "to_node_id",
    "edge_type",
    "feeder_id",
    "length_km",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
    "p_from_kw",
    "q_from_kvar",
    "p_to_kw",
    "q_to_kvar",
    "i_from_ka",
    "i_to_ka",
    "loading_percent",
    "loss_p_kw",
    "loss_q_kvar",
    "voltage_drop_pu",
    "thermal_violation",
    "label_valid_for_gnn",
    "invalid_reason",
]


def _graph_id(scenario_id: str, time_index: int | None) -> str:
    if time_index is None:
        return str(scenario_id)
    return f"{scenario_id}__t{int(time_index):03d}"


def _root_node_id(area_nodes: pd.DataFrame) -> str | None:
    if area_nodes.empty or "electrical_node_id" not in area_nodes.columns:
        return None
    node_type = area_nodes.get("node_type", pd.Series("", index=area_nodes.index)).astype(str)
    root = area_nodes[node_type.str.contains("transformer", case=False, na=False)]
    if root.empty:
        return str(area_nodes.iloc[0]["electrical_node_id"])
    return str(root.iloc[0]["electrical_node_id"])


def _topology_context(area_nodes: pd.DataFrame, area_edges: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    node_context: dict[str, dict[str, Any]] = {}
    edge_context: dict[str, dict[str, Any]] = {}
    for _, node in area_nodes.iterrows():
        node_id = str(node.get("electrical_node_id"))
        node_context[node_id] = {
            "node_type": node.get("node_type"),
            "feeder_id": node.get("outgoing_feeder_id", node.get("feeder_id")),
            "depth_to_root": _safe_float(node.get("depth_to_root"), np.nan),
            "path_r_ohm_to_root": _safe_float(node.get("path_r_ohm_to_root"), np.nan),
            "path_x_ohm_to_root": _safe_float(node.get("path_x_ohm_to_root"), np.nan),
            "base_p_kw": _safe_float(node.get("p_base_kw"), 0.0),
            "base_q_kvar": _safe_float(node.get("q_base_kvar"), 0.0),
        }
    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for _, edge in area_edges.iterrows():
        edge_id = str(edge.get("electrical_edge_id"))
        from_id = str(edge.get("from_node_id"))
        to_id = str(edge.get("to_node_id"))
        length_km = max(_safe_float(edge.get("length_km"), _safe_float(edge.get("length_m"), 0.0) / 1000.0), 0.0)
        r_total = length_km * _safe_float(edge.get("r_ohm_per_km"), 0.0)
        x_total = length_km * _safe_float(edge.get("x_ohm_per_km"), 0.0)
        context = {
            "edge_id": edge_id,
            "from_node_id": from_id,
            "to_node_id": to_id,
            "edge_type": edge.get("edge_type", edge.get("element_type")),
            "feeder_id": edge.get("outgoing_feeder_id", edge.get("feeder_id")),
            "length_km": length_km,
            "r_ohm_per_km": _safe_float(edge.get("r_ohm_per_km"), np.nan),
            "x_ohm_per_km": _safe_float(edge.get("x_ohm_per_km"), np.nan),
            "max_i_ka": _safe_float(edge.get("max_i_ka"), np.nan),
            "r_total_ohm": r_total,
            "x_total_ohm": x_total,
        }
        edge_context[edge_id] = context
        adjacency.setdefault(from_id, []).append((to_id, context))
        adjacency.setdefault(to_id, []).append((from_id, context))
    root_id = _root_node_id(area_nodes)
    if root_id is not None:
        queue: list[str] = [root_id]
        seen = {root_id}
        node_context.setdefault(root_id, {})
        node_context[root_id]["depth_to_root"] = 0
        node_context[root_id]["path_r_ohm_to_root"] = 0.0
        node_context[root_id]["path_x_ohm_to_root"] = 0.0
        node_context[root_id]["feeder_id"] = node_context[root_id].get("feeder_id") or "source"
        while queue:
            node_id = queue.pop(0)
            parent_ctx = node_context.get(node_id, {})
            for neighbor_id, edge_ctx in adjacency.get(node_id, []):
                if neighbor_id in seen:
                    continue
                seen.add(neighbor_id)
                queue.append(neighbor_id)
                feeder_id = edge_ctx.get("feeder_id") or parent_ctx.get("feeder_id")
                if node_id == root_id and not feeder_id:
                    feeder_id = edge_ctx.get("edge_id")
                node_context.setdefault(neighbor_id, {})
                node_context[neighbor_id]["depth_to_root"] = int(_safe_float(parent_ctx.get("depth_to_root"), 0.0)) + 1
                node_context[neighbor_id]["path_r_ohm_to_root"] = _safe_float(parent_ctx.get("path_r_ohm_to_root"), 0.0) + _safe_float(edge_ctx.get("r_total_ohm"), 0.0)
                node_context[neighbor_id]["path_x_ohm_to_root"] = _safe_float(parent_ctx.get("path_x_ohm_to_root"), 0.0) + _safe_float(edge_ctx.get("x_total_ohm"), 0.0)
                node_context[neighbor_id]["feeder_id"] = feeder_id
    return node_context, edge_context


def _injection_context(step_injections: pd.DataFrame) -> dict[str, dict[str, float]]:
    context: dict[str, dict[str, float]] = {}
    if step_injections.empty:
        return context
    injection_type = step_injections.get("injection_type", pd.Series("", index=step_injections.index)).astype(str).str.lower()
    synthetic = step_injections.get("synthetic_ev_session", pd.Series(False, index=step_injections.index)).fillna(False).astype(bool)
    is_ev = injection_type.str.contains("ev", regex=False) | synthetic
    for node_id, group in step_injections.groupby("electrical_node_id", sort=False):
        mask = is_ev.loc[group.index]
        base = group.loc[~mask]
        ev = group.loc[mask]
        context[str(node_id)] = {
            "base_p_kw": float(pd.to_numeric(base.get("p_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            "base_q_kvar": float(pd.to_numeric(base.get("q_kvar", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            "ev_p_kw": float(pd.to_numeric(ev.get("p_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            "ev_q_kvar": float(pd.to_numeric(ev.get("q_kvar", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            "total_p_kw": float(pd.to_numeric(group.get("p_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            "total_q_kvar": float(pd.to_numeric(group.get("q_kvar", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
        }
    return context


def _extract_pf_detail_rows(
    net: Any,
    scenario_id: str,
    secondary_area_id: str,
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    step_injections: pd.DataFrame,
    time_index: int,
    pf_mode_used: str,
    source_vm_pu: float,
    critical_time_index: int | None = None,
    critical_reason: str | None = None,
    selected_time_policy: str | None = None,
    selected_time_reason: str | None = None,
    pf_dataset_view: str = "PF_TIME_SLICE",
    area_offset: int | None = None,
    shard_id: str | None = None,
    worker_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    node_context, edge_context = _topology_context(area_nodes, area_edges)
    injection_context = _injection_context(step_injections)
    graph_id = _graph_id(scenario_id, time_index)
    is_critical_time = bool(critical_time_index is not None and int(time_index) == int(critical_time_index))
    if hasattr(net, "res_bus") and hasattr(net, "bus"):
        for bus_idx, res in net.res_bus.iterrows():
            node_id = str(net.bus.loc[bus_idx, "name"]) if bus_idx in net.bus.index else str(bus_idx)
            topo = node_context.get(node_id, {})
            inj = injection_context.get(node_id, {})
            vm_pu = _safe_float(res.get("vm_pu"), np.nan)
            node_rows.append(
                {
                    "graph_id": graph_id,
                    "scenario_id": scenario_id,
                    "secondary_area_id": secondary_area_id,
                    "area_offset": area_offset,
                    "shard_id": shard_id,
                    "worker_id": worker_id,
                    "time_index": int(time_index),
                    "is_critical_time": is_critical_time,
                    "critical_time_index": critical_time_index,
                    "critical_reason": critical_reason,
                    "selected_time_policy": selected_time_policy,
                    "selected_time_reason": selected_time_reason,
                    "pf_dataset_view": pf_dataset_view,
                    "pf_mode_used": pf_mode_used,
                    "source_vm_pu": float(source_vm_pu),
                    "node_id": node_id,
                    "pandapower_bus_id": int(bus_idx),
                    "node_type": topo.get("node_type"),
                    "feeder_id": topo.get("feeder_id"),
                    "depth_to_root": topo.get("depth_to_root"),
                    "path_r_ohm_to_root": topo.get("path_r_ohm_to_root"),
                    "path_x_ohm_to_root": topo.get("path_x_ohm_to_root"),
                    "base_p_kw": inj.get("base_p_kw", topo.get("base_p_kw", 0.0)),
                    "base_q_kvar": inj.get("base_q_kvar", topo.get("base_q_kvar", 0.0)),
                    "ev_p_kw": inj.get("ev_p_kw", 0.0),
                    "ev_q_kvar": inj.get("ev_q_kvar", 0.0),
                    "total_p_kw": inj.get("total_p_kw", inj.get("base_p_kw", topo.get("base_p_kw", 0.0))),
                    "total_q_kvar": inj.get("total_q_kvar", inj.get("base_q_kvar", topo.get("base_q_kvar", 0.0))),
                    "vm_pu": vm_pu,
                    "va_degree": _safe_float(res.get("va_degree"), np.nan),
                    "voltage_low_violation": bool(math.isfinite(vm_pu) and vm_pu < 0.95),
                    "voltage_high_violation": bool(math.isfinite(vm_pu) and vm_pu > 1.05),
                    "label_valid_for_gnn": True,
                    "invalid_reason": "",
                }
            )
    if hasattr(net, "res_line") and hasattr(net, "line"):
        for line_idx, res in net.res_line.iterrows():
            if line_idx not in net.line.index:
                continue
            line = net.line.loc[line_idx]
            from_bus = int(line.get("from_bus"))
            to_bus = int(line.get("to_bus"))
            from_node = str(net.bus.loc[from_bus, "name"]) if from_bus in net.bus.index else str(from_bus)
            to_node = str(net.bus.loc[to_bus, "name"]) if to_bus in net.bus.index else str(to_bus)
            edge_id = str(line.get("name", line_idx))
            edge_meta = edge_context.get(edge_id, {})
            loading = _safe_float(res.get("loading_percent"), np.nan)
            from_vm = _safe_float(net.res_bus.loc[from_bus, "vm_pu"], np.nan) if from_bus in net.res_bus.index else np.nan
            to_vm = _safe_float(net.res_bus.loc[to_bus, "vm_pu"], np.nan) if to_bus in net.res_bus.index else np.nan
            edge_rows.append(
                {
                    "graph_id": graph_id,
                    "scenario_id": scenario_id,
                    "secondary_area_id": secondary_area_id,
                    "area_offset": area_offset,
                    "shard_id": shard_id,
                    "worker_id": worker_id,
                    "time_index": int(time_index),
                    "is_critical_time": is_critical_time,
                    "critical_time_index": critical_time_index,
                    "critical_reason": critical_reason,
                    "selected_time_policy": selected_time_policy,
                    "selected_time_reason": selected_time_reason,
                    "pf_dataset_view": pf_dataset_view,
                    "pf_mode_used": pf_mode_used,
                    "source_vm_pu": float(source_vm_pu),
                    "edge_id": edge_id,
                    "from_node_id": from_node,
                    "to_node_id": to_node,
                    "edge_type": edge_meta.get("edge_type"),
                    "feeder_id": edge_meta.get("feeder_id"),
                    "length_km": _safe_float(line.get("length_km"), edge_meta.get("length_km", np.nan)),
                    "r_ohm_per_km": _safe_float(line.get("r_ohm_per_km"), edge_meta.get("r_ohm_per_km", np.nan)),
                    "x_ohm_per_km": _safe_float(line.get("x_ohm_per_km"), edge_meta.get("x_ohm_per_km", np.nan)),
                    "max_i_ka": _safe_float(line.get("max_i_ka"), edge_meta.get("max_i_ka", np.nan)),
                    "p_from_kw": _safe_float(res.get("p_from_mw"), np.nan) * 1000.0,
                    "q_from_kvar": _safe_float(res.get("q_from_mvar"), np.nan) * 1000.0,
                    "p_to_kw": _safe_float(res.get("p_to_mw"), np.nan) * 1000.0,
                    "q_to_kvar": _safe_float(res.get("q_to_mvar"), np.nan) * 1000.0,
                    "i_from_ka": _safe_float(res.get("i_from_ka"), _safe_float(res.get("i_ka"), np.nan)),
                    "i_to_ka": _safe_float(res.get("i_to_ka"), _safe_float(res.get("i_ka"), np.nan)),
                    "loading_percent": loading,
                    "loss_p_kw": _safe_float(res.get("pl_mw"), np.nan) * 1000.0,
                    "loss_q_kvar": _safe_float(res.get("ql_mvar"), np.nan) * 1000.0,
                    "voltage_drop_pu": from_vm - to_vm if math.isfinite(from_vm) and math.isfinite(to_vm) else np.nan,
                    "thermal_violation": bool(math.isfinite(loading) and loading > 100.0),
                    "label_valid_for_gnn": True,
                    "invalid_reason": "",
                }
            )
    return node_rows, edge_rows


def _run_single_pf(
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    injections: pd.DataFrame,
    transformer_kva: float,
    source_vm_pu: float = 1.0,
    return_details: bool = False,
    scenario_id: str | None = None,
    secondary_area_id: str | None = None,
    time_index: int | None = None,
    pf_mode_used: str | None = None,
    critical_time_index: int | None = None,
    critical_reason: str | None = None,
    selected_time_policy: str | None = None,
    selected_time_reason: str | None = None,
    pf_dataset_view: str = "PF_TIME_SLICE",
    area_offset: int | None = None,
    shard_id: str | None = None,
    worker_id: str | None = None,
) -> dict[str, Any]:
    try:
        import pandapower  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "pandapower is not importable in the PF worker process. "
            "This is a runtime packaging problem, not a physical infeasibility label. "
            "Ensure the Kaggle bundle's python_packages/ directory is on PYTHONPATH."
        ) from exc
    try:
        import pandapower as pp

        net, bus_by_node = _build_net(area_nodes, area_edges, source_vm_pu=source_vm_pu)
        total_p_kw = 0.0
        for node_id, group in injections.groupby("electrical_node_id"):
            p_kw = float(group["p_kw"].sum())
            q_kvar = float(group["q_kvar"].sum())
            if abs(p_kw) <= 1e-9 and abs(q_kvar) <= 1e-9:
                continue
            if str(node_id) not in bus_by_node:
                continue
            total_p_kw += max(p_kw, 0.0)
            pp.create_load(net, bus=bus_by_node[str(node_id)], p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0)
        try:
            from scipy.sparse.linalg import MatrixRankWarning
        except Exception:
            MatrixRankWarning = Warning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
            warnings.filterwarnings("ignore", category=MatrixRankWarning)
            pp.runpp(net, numba=False, max_iteration=30, tolerance_mva=1e-8)
        converged = bool(net.converged)
        if not converged:
            out = {"converged": False, "total_p_kw": total_p_kw, "source_vm_pu": source_vm_pu, "pf_error": "pandapower_not_converged"}
            if return_details:
                out["pf_node_labels"] = []
                out["pf_edge_labels"] = []
            return out
        max_line = float(net.res_line.loading_percent.max()) if len(net.res_line) else 0.0
        critical_idx = int(net.res_line.loading_percent.idxmax()) if len(net.res_line) else None
        critical_asset = str(net.line.loc[critical_idx, "name"]) if critical_idx is not None else None
        v_min_bus_idx = int(net.res_bus.vm_pu.idxmin()) if len(net.res_bus) else None
        v_max_bus_idx = int(net.res_bus.vm_pu.idxmax()) if len(net.res_bus) else None
        v_min_bus_id = str(net.bus.loc[v_min_bus_idx, "name"]) if v_min_bus_idx is not None else None
        v_max_bus_id = str(net.bus.loc[v_max_bus_idx, "name"]) if v_max_bus_idx is not None else None
        out = {
            "converged": True,
            "v_min_pu": float(net.res_bus.vm_pu.min()),
            "v_max_pu": float(net.res_bus.vm_pu.max()),
            "v_min_bus_id": v_min_bus_id,
            "v_max_bus_id": v_max_bus_id,
            "max_line_loading_percent": max_line,
            "max_trafo_loading_percent": float(total_p_kw / max(transformer_kva * 0.95, 1.0) * 100.0),
            "critical_element_id": critical_asset,
            "critical_element_type": "line" if critical_asset else None,
            "total_p_kw": total_p_kw,
            "total_loss_kw": float(net.res_line.pl_mw.sum() * 1000.0) if len(net.res_line) and "pl_mw" in net.res_line.columns else 0.0,
            "source_vm_pu": source_vm_pu,
            "pf_error": None,
        }
        if return_details:
            node_rows, edge_rows = _extract_pf_detail_rows(
                net,
                scenario_id=str(scenario_id or ""),
                secondary_area_id=str(secondary_area_id or ""),
                area_nodes=area_nodes,
                area_edges=area_edges,
                step_injections=injections,
                time_index=int(time_index if time_index is not None else -1),
                pf_mode_used=str(pf_mode_used or ""),
                source_vm_pu=source_vm_pu,
                critical_time_index=critical_time_index,
                critical_reason=critical_reason,
                selected_time_policy=selected_time_policy,
                selected_time_reason=selected_time_reason,
                pf_dataset_view=pf_dataset_view,
                area_offset=area_offset,
                shard_id=shard_id,
                worker_id=worker_id,
            )
            out["pf_node_labels"] = node_rows
            out["pf_edge_labels"] = edge_rows
        return out
    except Exception as exc:
        out = {
            "converged": False,
            "v_min_pu": None,
            "v_max_pu": None,
            "v_min_bus_id": None,
            "v_max_bus_id": None,
            "max_line_loading_percent": None,
            "max_trafo_loading_percent": None,
            "critical_element_id": None,
            "critical_element_type": "pf_exception",
            "total_p_kw": None,
            "source_vm_pu": source_vm_pu,
            "pf_error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }
        if return_details:
            out["pf_node_labels"] = []
            out["pf_edge_labels"] = []
        return out
