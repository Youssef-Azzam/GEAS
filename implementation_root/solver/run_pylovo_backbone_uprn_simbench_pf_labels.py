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


def _valid_for_gnn(row: pd.Series) -> tuple[bool, str]:
    reasons = []
    if not bool(row.get("pf_converged", False)):
        reasons.append("pf_not_converged")
    if bool(row.get("visual_hard", False)):
        reasons.append("visual_hard")
    if bool(row.get("density_hard", False)):
        reasons.append("density_hard")
    if bool(row.get("topology_hard", False)):
        reasons.append("topology_hard")
    if bool(row.get("production_proxy", False)) and bool(row.get("production_base_invalid", False)):
        reasons.append("production_base_invalid")
    if str(row.get("primary_class")) == "INFEASIBLE":
        reasons.append("infeasible_excluded_from_gnn")
    return (len(reasons) == 0, ";".join(reasons))


def _build_boundary_ladder_summary(labels: pd.DataFrame) -> pd.DataFrame:
    if labels.empty or "boundary_target" not in labels.columns:
        return pd.DataFrame()
    subset = labels[labels["boundary_target"].fillna(False).astype(bool)].copy()
    if subset.empty:
        return pd.DataFrame()
    subset["stress_ladder_step"] = pd.to_numeric(subset.get("stress_ladder_step"), errors="coerce").fillna(0).astype(int)
    subset["overall_tier_text"] = subset.get("overall_tier", pd.Series("", index=subset.index)).astype(str).str.lower()
    subset["primary_class_text"] = subset.get("primary_class", pd.Series("", index=subset.index)).astype(str).str.upper()
    rows: list[dict[str, Any]] = []
    for area_id, group in subset.sort_values("stress_ladder_step").groupby("secondary_area_id", sort=False):
        near_or_worse = group[group["overall_tier_text"].isin(["near", "violation", "infeasible"]) | group["primary_class_text"].isin(["NEAR", "VIOLATION", "INFEASIBLE"])]
        violation_or_worse = group[group["overall_tier_text"].isin(["violation", "infeasible"]) | group["primary_class_text"].isin(["VIOLATION", "INFEASIBLE"])]
        first_near = near_or_worse.iloc[0] if not near_or_worse.empty else None
        first_violation = violation_or_worse.iloc[0] if not violation_or_worse.empty else None
        last_safe = group[group["overall_tier_text"].eq("safe") | group["primary_class_text"].eq("SAFE")]
        last_safe_row = last_safe.iloc[-1] if not last_safe.empty else None
        rows.append(
            {
                "secondary_area_id": area_id,
                "boundary_probe_count": int(len(group)),
                "last_safe_ladder_step": None if last_safe_row is None else int(last_safe_row["stress_ladder_step"]),
                "last_safe_scenario_id": None if last_safe_row is None else last_safe_row.get("scenario_id"),
                "first_near_or_worse_ladder_step": None if first_near is None else int(first_near["stress_ladder_step"]),
                "first_near_or_worse_scenario_id": None if first_near is None else first_near.get("scenario_id"),
                "first_near_or_worse_class": None if first_near is None else first_near.get("primary_class"),
                "first_near_or_worse_voltage_tier": None if first_near is None else first_near.get("voltage_tier"),
                "first_near_or_worse_line_tier": None if first_near is None else first_near.get("line_tier"),
                "first_near_or_worse_trafo_tier": None if first_near is None else first_near.get("trafo_tier"),
                "first_violation_ladder_step": None if first_violation is None else int(first_violation["stress_ladder_step"]),
                "first_violation_scenario_id": None if first_violation is None else first_violation.get("scenario_id"),
                "first_violation_class": None if first_violation is None else first_violation.get("primary_class"),
                "first_violation_voltage_tier": None if first_violation is None else first_violation.get("voltage_tier"),
                "first_violation_line_tier": None if first_violation is None else first_violation.get("line_tier"),
                "first_violation_trafo_tier": None if first_violation is None else first_violation.get("trafo_tier"),
            }
        )
    return pd.DataFrame(rows)


def _ev_injection_mask(injections: pd.DataFrame) -> pd.Series:
    if injections.empty:
        return pd.Series(dtype=bool)
    injection_type = injections.get("injection_type", pd.Series("", index=injections.index)).astype(str).str.lower()
    synthetic = injections.get("synthetic_ev_session", pd.Series(False, index=injections.index)).fillna(False).astype(bool)
    return injection_type.str.contains("ev", regex=False) | synthetic


def _selected_policy_times(scenario: pd.Series, scenario_injections: pd.DataFrame, sample_count: int) -> list[int]:
    if scenario_injections.empty or "time_index" not in scenario_injections.columns:
        return []
    sample_count = max(1, int(sample_count))
    time_series = pd.to_numeric(scenario_injections["time_index"], errors="coerce").dropna().astype(int)
    unique_times = sorted(time_series.unique().tolist())
    if not unique_times:
        return []
    selected: dict[int, str] = {}

    def add(time_value: Any, reason: str) -> None:
        if time_value is None or pd.isna(time_value):
            return
        time_index = int(float(time_value))
        if time_index in unique_times and len(selected) < sample_count:
            selected.setdefault(time_index, reason)

    totals = scenario_injections.groupby("time_index")["p_kw"].sum().astype(float)
    if not totals.empty:
        add(totals.idxmax(), "total_peak_load_time")
    base = scenario_injections.loc[~_ev_injection_mask(scenario_injections)]
    if not base.empty:
        add(base.groupby("time_index")["p_kw"].sum().astype(float).idxmax(), "peak_base_load_time")
    ev = scenario_injections.loc[_ev_injection_mask(scenario_injections)]
    if not ev.empty:
        add(ev.groupby("time_index")["p_kw"].sum().astype(float).idxmax(), "peak_ev_time")
    add(scenario.get("critical_time_index"), "scenario_family_default_critical_time")

    for time_index in np.linspace(unique_times[0], unique_times[-1], num=min(sample_count, len(unique_times))):
        add(round(time_index), "even_day_coverage_time")

    if len(selected) < sample_count:
        seed = int(_safe_float(scenario.get("scenario_seed"), 7.0))
        rng = np.random.default_rng(seed)
        remaining = [time_index for time_index in unique_times if time_index not in selected]
        if remaining:
            draw_count = min(sample_count - len(selected), len(remaining))
            for time_index in sorted(rng.choice(remaining, size=draw_count, replace=False).tolist()):
                add(time_index, "seeded_random_time")
    return sorted(selected)


def _selected_time_policy_for_mode(pf_mode_used: str, pf_detail_mode: str) -> str | None:
    if pf_detail_mode == "all":
        return "all_time_indices"
    if pf_detail_mode == "sampled" and is_sampled_pf_mode(pf_mode_used):
        return f"{pf_mode_used}_policy_peak_base_ev_even_seeded"
    return None


def _selected_time_reason_for_mode(pf_mode_used: str, pf_detail_mode: str) -> str | None:
    if pf_detail_mode == "all":
        return "all_time_indices"
    if pf_detail_mode == "sampled" and is_sampled_pf_mode(pf_mode_used):
        return f"{pf_mode_used}_selected_time"
    return None


def _pf_dataset_view_for_mode(pf_mode_used: str, pf_detail_mode: str) -> str:
    if pf_detail_mode == "all":
        return "PF_FULL_TIME_SLICE"
    if pf_detail_mode == "sampled" and is_sampled_pf_mode(pf_mode_used):
        return "PF_SAMPLED_TIME_SLICE"
    return "PF_GRAPH_SUMMARY_ONLY"


def _selected_sampled_times(
    scenario: pd.Series,
    scenario_injections: pd.DataFrame,
    timestep_results: list[dict[str, Any]],
    critical_time_index: int | None,
) -> dict[int, str]:
    selected: dict[int, str] = {}
    if critical_time_index is not None:
        selected[int(critical_time_index)] = "critical_time"
    if scenario_injections.empty or "time_index" not in scenario_injections.columns:
        return selected
    base_mask = ~_ev_injection_mask(scenario_injections)
    base = scenario_injections.loc[base_mask]
    if not base.empty:
        selected[int(base.groupby("time_index")["p_kw"].sum().astype(float).idxmax())] = "peak_base_load_time"
    ev = scenario_injections.loc[~base_mask]
    if not ev.empty:
        selected[int(ev.groupby("time_index")["p_kw"].sum().astype(float).idxmax())] = "peak_ev_time"
    if timestep_results:
        scored = pd.DataFrame(timestep_results)
        if "stress_score" in scored.columns and "time_index" in scored.columns:
            scored["stress_score_numeric"] = pd.to_numeric(scored["stress_score"], errors="coerce")
            for threshold, reason in [(0.33, "near_safe_boundary_proxy"), (1.0, "near_violation_boundary_proxy")]:
                candidate = scored.iloc[(scored["stress_score_numeric"] - threshold).abs().argsort()[:1]]
                if not candidate.empty and not pd.isna(candidate.iloc[0].get("time_index")):
                    selected[int(candidate.iloc[0]["time_index"])] = reason
    unique_times = sorted(pd.to_numeric(scenario_injections["time_index"], errors="coerce").dropna().astype(int).unique().tolist())
    if unique_times:
        seed = int(_safe_float(scenario.get("scenario_seed"), 7.0))
        rng = np.random.default_rng(seed)
        sample_count = min(2, len(unique_times))
        for time_index in sorted(rng.choice(unique_times, size=sample_count, replace=False).tolist()):
            selected.setdefault(int(time_index), "seeded_random_time")
    return dict(sorted(selected.items()))


def _merge_invalid_reasons(existing: Any, addition: str) -> str:
    parts = [part for part in str(existing or "").split(";") if part]
    if addition and addition not in parts:
        parts.append(addition)
    return ";".join(parts)


def _finalize_detail_validity(details: pd.DataFrame, labels: pd.DataFrame, kind: str) -> pd.DataFrame:
    if details.empty:
        return details
    out = details.copy()
    label_cols = [
        "scenario_id",
        "critical_time_index",
        "label_valid_for_gnn",
        "reason_if_not_valid",
        "pf_converged",
    ]
    available = [column for column in label_cols if column in labels.columns]
    if available:
        merged = out.merge(labels[available].drop_duplicates("scenario_id"), on="scenario_id", how="left", suffixes=("", "_scenario"))
        if "critical_time_index_scenario" in merged.columns:
            merged["critical_time_index"] = merged["critical_time_index"].where(merged["critical_time_index"].notna(), merged["critical_time_index_scenario"])
            merged = merged.drop(columns=["critical_time_index_scenario"])
        if "label_valid_for_gnn_scenario" in merged.columns:
            merged["label_valid_for_gnn"] = merged["label_valid_for_gnn_scenario"].fillna(False).astype(bool)
            merged = merged.drop(columns=["label_valid_for_gnn_scenario"])
        if "reason_if_not_valid" in merged.columns:
            merged["invalid_reason"] = merged["reason_if_not_valid"].fillna("").astype(str)
            merged = merged.drop(columns=["reason_if_not_valid"])
        out = merged
    out["is_critical_time"] = pd.to_numeric(out["time_index"], errors="coerce").eq(pd.to_numeric(out["critical_time_index"], errors="coerce"))
    out["graph_id"] = [_graph_id(str(row["scenario_id"]), int(row["time_index"])) for _, row in out.iterrows()]
    out["label_valid_for_gnn"] = out.get("label_valid_for_gnn", pd.Series(True, index=out.index)).fillna(False).astype(bool)
    out["invalid_reason"] = out.get("invalid_reason", pd.Series("", index=out.index)).fillna("").astype(str)
    if kind == "node":
        vm = pd.to_numeric(out.get("vm_pu"), errors="coerce")
        bad = vm.isna()
        out.loc[bad, "label_valid_for_gnn"] = False
        out.loc[bad, "invalid_reason"] = out.loc[bad, "invalid_reason"].map(lambda value: _merge_invalid_reasons(value, "missing_vm_pu"))
    else:
        pd.to_numeric(out.get("loading_percent"), errors="coerce")
        pd.to_numeric(out.get("length_km"), errors="coerce")
        for column, reason in [
            ("loading_percent", "missing_loading_percent"),
            ("length_km", "nonpositive_line_length"),
            ("r_ohm_per_km", "missing_r_ohm_per_km"),
            ("x_ohm_per_km", "missing_x_ohm_per_km"),
            ("max_i_ka", "missing_max_i_ka"),
        ]:
            values = pd.to_numeric(out.get(column), errors="coerce")
            bad = values.isna() if column != "length_km" else (values.isna() | (values <= 0.0))
            out.loc[bad, "label_valid_for_gnn"] = False
            out.loc[bad, "invalid_reason"] = out.loc[bad, "invalid_reason"].map(lambda value, r=reason: _merge_invalid_reasons(value, r))
        out["thermal_violation"] = pd.to_numeric(out.get("loading_percent"), errors="coerce").gt(100.0).fillna(False)
    return out


def _report_prefix(label_root: Path) -> str:
    name = label_root.name
    if "pylovo_backbone_uprn_simbench_pf_labels_" in name:
        payload = name.split("pylovo_backbone_uprn_simbench_pf_labels_", 1)[1]
        parts = payload.split("_")
        area_count = 5
        suffix = "001"
        if parts and parts[0].endswith("area"):
            try:
                area_count = int(parts[0].replace("area", ""))
            except ValueError:
                area_count = 5
            suffix = "_".join(parts[1:]) or "001"
        base = "pylovo_backbone_uprn_simbench" if suffix == "001" else f"pylovo_backbone_uprn_simbench_{suffix}"
        return base if area_count == 5 else f"{base}_{area_count:03d}"
    return "pylovo_backbone_uprn_simbench"


def _failure_modes(label: pd.Series, edge: pd.Series | None, downstream: dict[str, Any], transformer_ratio: float) -> list[str]:
    modes: list[str] = []
    if transformer_ratio >= 1.0 or _safe_float(label.get("max_trafo_loading_percent")) >= 100.0:
        modes.append("transformer_capacity")
    line_loading = _safe_float(label.get("max_line_loading_percent"))
    if line_loading >= 100.0:
        modes.append("branch_ampacity")
    if _safe_float(label.get("v_min_pu"), 1.0) < 0.95:
        modes.append("branch_voltage_drop")
    if _safe_float(downstream.get("downstream_customer_count")) > 180 or _safe_float(downstream.get("downstream_base_kw")) > 120.0:
        modes.append("excessive_downstream_load_concentration")
    if transformer_ratio >= 0.90 and _safe_float(label.get("admd_kw_per_customer"), 0.75) >= 0.75:
        modes.append("base_demand_proxy")
    if edge is not None and str(edge.get("cable_class_id", edge.get("cable_type_id", ""))).lower().find("service") >= 0 and str(edge.get("edge_type")) != "service_lateral":
        modes.append("weak_cable_assignment")
    return modes or ["no_hard_failure_or_minor_near_limit"]


def write_pf_failure_diagnosis(
    topology_root: Path,
    scenario_root: Path,
    label_root: Path,
    report_prefix: str = "pylovo_backbone_uprn_simbench_fix1",
    source_snapshot: str = "fix1",
) -> pd.DataFrame:
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    labels = pd.read_parquet(label_root / "labels.parquet")
    candidate_by_area = candidates.set_index("secondary_area_id").to_dict("index")
    manifest_by_id = manifest.set_index("scenario_id").to_dict("index")
    rows: list[dict[str, Any]] = []
    for _, label in labels[labels["scenario_family"].astype(str).eq("production_base_no_ev")].iterrows():
        area_id = str(label["secondary_area_id"])
        area_nodes = nodes[nodes["secondary_area_id"].astype(str).eq(area_id)].copy()
        area_edges = edges[edges["secondary_area_id"].astype(str).eq(area_id)].copy()
        edge_metrics = _edge_downstream_metrics(area_nodes, area_edges)
        scenario = manifest_by_id.get(str(label["scenario_id"]), {})
        area_injections = injections[injections["scenario_id"].astype(str).eq(str(label["scenario_id"]))]
        critical_time = label.get("critical_time_index")
        if pd.isna(critical_time) and not area_injections.empty:
            critical_time = area_injections.groupby("time_index")["p_kw"].sum().astype(float).idxmax()
        step_injections = area_injections[area_injections["time_index"].eq(int(critical_time))] if not pd.isna(critical_time) else area_injections
        transformer_kva = _safe_float(candidate_by_area.get(area_id, {}).get("onan_kva_total"), 630.0)
        pf = _run_single_pf(area_nodes, area_edges, step_injections, transformer_kva)
        critical_edge_id = str(pf.get("critical_element_id") or label.get("critical_element_id") or "")
        edge_match = area_edges[area_edges["electrical_edge_id"].astype(str).eq(critical_edge_id)]
        edge = edge_match.iloc[0] if not edge_match.empty else None
        downstream = edge_metrics.get(critical_edge_id, {})
        candidate = candidate_by_area.get(area_id, {})
        customer_count = int(_safe_float(candidate.get("customer_count_proxy"), 0.0))
        total_base_kw = float(pd.to_numeric(area_nodes["p_base_kw"], errors="coerce").fillna(0.0).sum())
        total_base_kvar = float(pd.to_numeric(area_nodes["q_base_kvar"], errors="coerce").fillna(0.0).sum())
        usable_kw = transformer_kva * 0.95
        ratio = total_base_kw / max(usable_kw, 1.0)
        admd = _safe_float(scenario.get("admd_kw_per_customer"), total_base_kw / max(customer_count, 1))
        modes = _failure_modes(label, edge, downstream, ratio)
        rows.append(
            {
                "source_snapshot": source_snapshot,
                "area_id": area_id,
                "scenario_id": label["scenario_id"],
                "scenario_family": label["scenario_family"],
                "transformer_kva_evidence": transformer_kva,
                "customer_count_proxy": customer_count,
                "uprn_count": int(_safe_float(candidate.get("uprn_count"), 0.0)),
                "service_terminal_count": int(_safe_float(candidate.get("service_terminal_count"), 0.0)),
                "admd_kw_per_customer_used": admd,
                "total_base_kw": total_base_kw,
                "total_base_kvar": total_base_kvar,
                "transformer_usable_kw": usable_kw,
                "base_kw_to_usable_transformer_kw": ratio,
                "min_voltage_bus": pf.get("v_min_bus_id"),
                "v_min_pu": pf.get("v_min_pu"),
                "max_line_loading_percent": pf.get("max_line_loading_percent"),
                "max_transformer_loading_percent": pf.get("max_trafo_loading_percent"),
                "max_line_loading_edge": critical_edge_id,
                "critical_edge_type": None if edge is None else edge.get("edge_type"),
                "critical_edge_downstream_customer_count": downstream.get("downstream_customer_count"),
                "critical_edge_downstream_kw": downstream.get("downstream_base_kw"),
                "critical_edge_downstream_kva": downstream.get("downstream_base_kva"),
                "critical_edge_length_m": None if edge is None else _safe_float(edge.get("length_m")),
                "critical_edge_r_ohm_per_km": None if edge is None else _safe_float(edge.get("r_ohm_per_km")),
                "critical_edge_x_ohm_per_km": None if edge is None else _safe_float(edge.get("x_ohm_per_km")),
                "critical_edge_max_i_ka": None if edge is None else _safe_float(edge.get("max_i_ka")),
                "critical_edge_cable_class_id": None if edge is None else edge.get("cable_class_id", edge.get("cable_type_id")),
                "failure_modes": ";".join(modes),
                "failure_primary": modes[0],
            }
        )
    df = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / f"{report_prefix}_pf_failure_diagnosis.csv", index=False)
    report = {
        "artifact": f"{report_prefix}_pf_failure_diagnosis",
        "generated_at_utc": now_utc(),
        "source_snapshot": source_snapshot,
        "rows": df.to_dict("records"),
    }
    write_json(REPORTS / f"{report_prefix}_pf_failure_diagnosis.json", report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench Fix1 PF Failure Diagnosis",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"Source snapshot: `{source_snapshot}`",
        "",
        "| Area | Class | ADMD | Base/usable trafo | V min | Max line % | Critical edge type | Downstream customers | Failure modes |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    label_by_area = labels[labels["scenario_family"].astype(str).eq("production_base_no_ev")].set_index("secondary_area_id")
    for _, row in df.iterrows():
        label_row = label_by_area.loc[row["area_id"]]
        lines.append(
            f"| `{row['area_id']}` | `{label_row['primary_class']}` | {row['admd_kw_per_customer_used']:.2f} | "
            f"{row['base_kw_to_usable_transformer_kw']:.3f} | {_safe_float(row['v_min_pu']):.3f} | "
            f"{_safe_float(row['max_line_loading_percent']):.1f} | `{row['critical_edge_type']}` | "
            f"{row['critical_edge_downstream_customer_count']} | `{row['failure_modes']}` |"
        )
    (REPORTS / f"{report_prefix}_pf_failure_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    return df


def write_admd_sensitivity_report(labels: pd.DataFrame, report_prefix: str = "pylovo_backbone_uprn_simbench_fix1") -> pd.DataFrame:
    families = {
        "production_base_no_ev_low_admd": 0.45,
        "production_base_no_ev": 0.60,
        "production_base_no_ev_high_admd": 0.75,
    }
    rows = []
    for family, admd in families.items():
        subset = labels[labels["scenario_family"].astype(str).eq(family)]
        for _, row in subset.iterrows():
            rows.append(
                {
                    "secondary_area_id": row["secondary_area_id"],
                    "scenario_family": family,
                    "admd_kw_per_customer": admd,
                    "primary_class": row["primary_class"],
                    "v_min_pu": row["v_min_pu"],
                    "max_line_loading_percent": row["max_line_loading_percent"],
                    "max_trafo_loading_percent": row["max_trafo_loading_percent"],
                    "critical_element_id": row["critical_element_id"],
                    "pf_converged": row["pf_converged"],
                    "production_mid_physically_plausible": None,
                    "production_high_sensitivity_only": bool(admd >= 0.75),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        mid = df[df["admd_kw_per_customer"].eq(0.60)][["secondary_area_id", "primary_class"]].set_index("secondary_area_id")
        low = df[df["admd_kw_per_customer"].eq(0.45)][["secondary_area_id", "primary_class"]].set_index("secondary_area_id")
        for idx, row in df.iterrows():
            if row["admd_kw_per_customer"] != 0.60:
                continue
            low_class = str(low.loc[row["secondary_area_id"], "primary_class"]) if row["secondary_area_id"] in low.index else ""
            mid_class = str(row["primary_class"])
            plausible = mid_class in {"SAFE", "NEAR"}
            review = low_class == "VIOLATION" and mid_class == "VIOLATION"
            df.at[idx, "production_mid_physically_plausible"] = bool(plausible)
            df.at[idx, "production_base_invalid_or_topology_needs_manual_review"] = bool(review)
        for idx, row in df.iterrows():
            if row["admd_kw_per_customer"] == 0.60:
                continue
            if row["secondary_area_id"] in mid.index:
                df.at[idx, "production_mid_physically_plausible"] = bool(str(mid.loc[row["secondary_area_id"], "primary_class"]) in {"SAFE", "NEAR"})
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / f"{report_prefix}_admd_sensitivity.csv", index=False)
    report = {
        "artifact": f"{report_prefix}_admd_sensitivity",
        "generated_at_utc": now_utc(),
        "admd_values_tested": [0.45, 0.60, 0.75],
        "rows": df.to_dict("records"),
    }
    write_json(REPORTS / f"{report_prefix}_admd_sensitivity.json", report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench Fix1 ADMD Sensitivity",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "| Area | ADMD | Class | V min | Max line % | Max trafo % | Mid plausible | High sensitivity only |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| `{row['secondary_area_id']}` | {row['admd_kw_per_customer']:.2f} | `{row['primary_class']}` | "
            f"{_safe_float(row['v_min_pu']):.3f} | {_safe_float(row['max_line_loading_percent']):.1f} | "
            f"{_safe_float(row['max_trafo_loading_percent']):.1f} | `{row.get('production_mid_physically_plausible')}` | "
            f"`{row['production_high_sensitivity_only']}` |"
        )
    (REPORTS / f"{report_prefix}_admd_sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    return df


def run_pf_labels(
    topology_root: Path = TOPOLOGY_ROOT,
    scenario_root: Path = SCENARIO_ROOT,
    label_root: Path = LABEL_ROOT,
    pf_mode: str = "peak",
    source_vm_pu: float = 1.0,
    pf_detail_mode: str = "none",
    area_offset: int | None = None,
    shard_id: str | None = None,
    worker_id: str | None = None,
    visual_review_status: str = "unknown",
    visual_waiver_applied: bool = False,
) -> dict[str, Any]:
    pf_mode = str(pf_mode or "peak").lower()
    if pf_mode not in {"peak", "full48", "full96", "auto"} and not is_sampled_pf_mode(pf_mode):
        raise ValueError(f"Unsupported pf_mode: {pf_mode}")
    pf_detail_mode = str(pf_detail_mode or "none").lower()
    if pf_detail_mode not in {"none", "critical", "sampled", "all"}:
        raise ValueError(f"Unsupported pf_detail_mode: {pf_detail_mode}")
    label_root.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    qa = pd.read_parquet(topology_root / "topology_qa.parquet")
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")

    candidate_by_area = candidates.set_index("secondary_area_id").to_dict("index")
    qa_by_area = qa.set_index("secondary_area_id").to_dict("index")
    nodes_by_area = {str(area_id): group.copy() for area_id, group in nodes.groupby("secondary_area_id", sort=False)}
    edges_by_area = {str(area_id): group.copy() for area_id, group in edges.groupby("secondary_area_id", sort=False)}
    injections_by_scenario = {
        str(scenario_id): group.copy() for scenario_id, group in injections.groupby("scenario_id", sort=False)
    }
    step_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    critical_rows: list[dict[str, Any]] = []
    node_detail_rows: list[dict[str, Any]] = []
    edge_detail_rows: list[dict[str, Any]] = []

    def _scenario_mode(scenario: pd.Series) -> str:
        if pf_mode == "auto":
            return "full48" if bool(scenario.get("production_proxy", False)) else "peak"
        return pf_mode

    def _scenario_pf_work_units(scenario: pd.Series) -> int:
        scenario_injections = injections_by_scenario.get(str(scenario["scenario_id"]))
        if scenario_injections is None or scenario_injections.empty:
            return 0
        scenario_mode = _scenario_mode(scenario)
        if scenario_mode == "peak":
            return 1
        if is_sampled_pf_mode(scenario_mode):
            return min(sampled_pf_step_count(scenario_mode), int(scenario_injections["time_index"].nunique()))
        return int(scenario_injections["time_index"].nunique())

    def _force_classification_infeasible(scenario: pd.Series) -> bool:
        value = scenario.get("force_classification_infeasible", False)
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}
        try:
            if pd.isna(value):
                return False
        except (TypeError, ValueError):
            pass
        return bool(value)

    scenario_work_units = [_scenario_pf_work_units(scenario) for _, scenario in manifest.iterrows()]
    total_pf_runs = int(sum(scenario_work_units))
    completed_pf_runs = 0
    pf_start = time.perf_counter()
    partial_labels_path = label_root / "_partial_labels.parquet"
    partial_steps_path = label_root / "_partial_per_step_summary.parquet"
    partial_critical_path = label_root / "_partial_critical_events.parquet"
    partial_node_details_path = label_root / "_partial_pf_node_labels.parquet"
    partial_edge_details_path = label_root / "_partial_pf_edge_labels.parquet"
    progress_path = label_root / "pf_progress_checkpoint.json"
    completed_scenario_ids: set[str] = set()

    if partial_labels_path.exists() and not (label_root / "labels.parquet").exists():
        partial_labels = pd.read_parquet(partial_labels_path)
        label_rows = partial_labels.to_dict("records")
        completed_scenario_ids = set(partial_labels["scenario_id"].astype(str)) if "scenario_id" in partial_labels.columns else set()
        if partial_steps_path.exists():
            partial_steps = pd.read_parquet(partial_steps_path)
            step_rows = partial_steps.to_dict("records")
            completed_pf_runs = int(len(partial_steps))
        if partial_critical_path.exists():
            partial_critical = pd.read_parquet(partial_critical_path)
            critical_rows = partial_critical.to_dict("records")
        if pf_detail_mode != "none" and partial_node_details_path.exists():
            partial_nodes = pd.read_parquet(partial_node_details_path)
            node_detail_rows = partial_nodes.to_dict("records")
        if pf_detail_mode != "none" and partial_edge_details_path.exists():
            partial_edges = pd.read_parquet(partial_edge_details_path)
            edge_detail_rows = partial_edges.to_dict("records")
        _progress_log(
            f"resuming PF partials: completed_scenarios={len(completed_scenario_ids)}, "
            f"completed_pf_runs={completed_pf_runs}/{total_pf_runs}"
        )

    def _write_partials(last_scenario_id: str) -> None:
        if label_rows:
            pd.DataFrame(label_rows).to_parquet(partial_labels_path, index=False)
        if step_rows:
            pd.DataFrame(step_rows).to_parquet(partial_steps_path, index=False)
        if critical_rows:
            pd.DataFrame(critical_rows).to_parquet(partial_critical_path, index=False)
        if pf_detail_mode != "none" and node_detail_rows:
            pd.DataFrame(node_detail_rows, columns=PF_NODE_LABEL_COLUMNS).to_parquet(partial_node_details_path, index=False)
        if pf_detail_mode != "none" and edge_detail_rows:
            pd.DataFrame(edge_detail_rows, columns=PF_EDGE_LABEL_COLUMNS).to_parquet(partial_edge_details_path, index=False)
        write_json(
            progress_path,
            {
                "generated_at_utc": now_utc(),
                "last_completed_scenario_id": last_scenario_id,
                "completed_scenario_count": len(label_rows),
                "total_scenario_count": int(len(manifest)),
                "completed_pf_runs": int(completed_pf_runs),
                "estimated_total_pf_runs": int(total_pf_runs),
                "pf_detail_mode": pf_detail_mode,
                "pf_node_label_rows": int(len(node_detail_rows)),
                "pf_edge_label_rows": int(len(edge_detail_rows)),
                "elapsed_seconds": float(time.perf_counter() - pf_start),
            },
        )

    _progress_log(
        f"starting PF labels: scenarios={len(manifest)}, estimated_pf_runs={total_pf_runs}, "
        f"mode={pf_mode}, detail_mode={pf_detail_mode}, source_vm_pu={source_vm_pu}, output={label_root}"
    )

    for scenario_index, (_, scenario) in enumerate(manifest.iterrows(), start=1):
        area_id = str(scenario["secondary_area_id"])
        scenario_id = str(scenario["scenario_id"])
        if scenario_id in completed_scenario_ids:
            _progress_log(f"scenario {scenario_index}/{len(manifest)} already complete, skipping: {scenario_id}")
            continue
        area_nodes = nodes_by_area.get(area_id, pd.DataFrame())
        area_edges = edges_by_area.get(area_id, pd.DataFrame())
        transformer_kva = _safe_float(candidate_by_area.get(area_id, {}).get("onan_kva_total"), 630.0)
        scenario_all_injections = injections_by_scenario.get(scenario_id, pd.DataFrame(columns=injections.columns))
        area_injections = scenario_all_injections.copy()
        scenario_pf_mode = _scenario_mode(scenario)
        if scenario_pf_mode == "peak" and not area_injections.empty:
            critical_time = (
                area_injections.groupby("time_index")["p_kw"].sum().astype(float).idxmax()
            )
            area_injections = area_injections[area_injections["time_index"].eq(critical_time)].copy()
        elif is_sampled_pf_mode(scenario_pf_mode) and not area_injections.empty:
            selected_times = _selected_policy_times(
                scenario,
                scenario_all_injections,
                sample_count=sampled_pf_step_count(scenario_pf_mode),
            )
            area_injections = area_injections[area_injections["time_index"].astype(int).isin(selected_times)].copy()
        force_infeasible = _force_classification_infeasible(scenario)
        timestep_results = []
        expected_steps = int(area_injections["time_index"].nunique()) if not area_injections.empty else 0
        scenario_start = time.perf_counter()
        _progress_log(
            f"scenario {scenario_index}/{len(manifest)} start: {scenario_id} "
            f"area={area_id} family={scenario['scenario_family']} mode={scenario_pf_mode} steps={expected_steps}"
        )
        for step_index, (time_index, step_injections) in enumerate(area_injections.groupby("time_index"), start=1):
            if force_infeasible:
                pf = {
                    "converged": False,
                    "v_min_pu": None,
                    "v_max_pu": None,
                    "v_min_bus_id": None,
                    "v_max_bus_id": None,
                    "max_line_loading_percent": None,
                    "max_trafo_loading_percent": None,
                    "critical_element_id": None,
                    "critical_element_type": None,
                    "total_p_kw": float(pd.to_numeric(step_injections.get("p_kw", 0.0), errors="coerce").fillna(0.0).sum()),
                    "total_loss_kw": None,
                    "pf_error": "diagnostic_forced_infeasible_probe",
                }
            else:
                pf = _run_single_pf(
                    area_nodes,
                    area_edges,
                    step_injections,
                    transformer_kva,
                    source_vm_pu=source_vm_pu,
                    return_details=pf_detail_mode == "all" or (pf_detail_mode == "sampled" and is_sampled_pf_mode(scenario_pf_mode)),
                    scenario_id=scenario_id,
                    secondary_area_id=area_id,
                    time_index=int(time_index),
                    pf_mode_used=scenario_pf_mode,
                    selected_time_policy=_selected_time_policy_for_mode(scenario_pf_mode, pf_detail_mode),
                    selected_time_reason=_selected_time_reason_for_mode(scenario_pf_mode, pf_detail_mode),
                    pf_dataset_view=_pf_dataset_view_for_mode(scenario_pf_mode, pf_detail_mode),
                    area_offset=area_offset,
                    shard_id=shard_id,
                    worker_id=worker_id,
                )
            if (pf_detail_mode == "all" or (pf_detail_mode == "sampled" and is_sampled_pf_mode(scenario_pf_mode))) and bool(pf.get("converged")):
                node_detail_rows.extend(pf.get("pf_node_labels", []))
                edge_detail_rows.extend(pf.get("pf_edge_labels", []))
            completed_pf_runs += 1
            stress = compute_timestep_stress(
                pf.get("v_min_pu"),
                pf.get("v_max_pu"),
                pf.get("max_line_loading_percent"),
                pf.get("max_trafo_loading_percent"),
                converged=bool(pf.get("converged")),
            )
            step = {
                "scenario_id": scenario["scenario_id"],
                "secondary_area_id": area_id,
                "time_index": int(time_index),
                "pf_converged": bool(pf.get("converged")),
                "v_min_pu": pf.get("v_min_pu"),
                "v_max_pu": pf.get("v_max_pu"),
                "v_min_bus_id": pf.get("v_min_bus_id"),
                "v_max_bus_id": pf.get("v_max_bus_id"),
                "max_line_loading_percent": pf.get("max_line_loading_percent"),
                "max_trafo_loading_percent": pf.get("max_trafo_loading_percent"),
                "critical_element_id": pf.get("critical_element_id"),
                "critical_element_type": pf.get("critical_element_type"),
                "total_p_kw": pf.get("total_p_kw"),
                "total_loss_kw": pf.get("total_loss_kw"),
                "pf_error": pf.get("pf_error"),
                "pf_mode_requested": pf_mode,
                "pf_mode_used": scenario_pf_mode,
                "source_vm_pu": source_vm_pu,
                "force_classification_infeasible": bool(force_infeasible),
                **stress,
            }
            step_rows.append(step)
            timestep_results.append(step)
            if scenario_pf_mode.startswith("full") and (step_index % 12 == 0 or step_index == expected_steps):
                _progress_log(
                    f"scenario {scenario_index}/{len(manifest)} step {step_index}/{expected_steps}; "
                    f"{_eta_text(pf_start, completed_pf_runs, total_pf_runs)}"
                )
        if not timestep_results:
            timestep_results = [
                {
                    **compute_timestep_stress(None, None, None, None, converged=False),
                    "pf_converged": False,
                    "time_index": None,
                    "pf_error": "no_injections",
                }
            ]
        worst = max(timestep_results, key=lambda item: float(item.get("stress_score") or 0.0))
        if (
            pf_detail_mode in {"critical", "sampled"}
            and not (pf_detail_mode == "sampled" and is_sampled_pf_mode(scenario_pf_mode))
            and bool(worst.get("pf_converged"))
            and worst.get("time_index") is not None
        ):
            critical_time = int(worst["time_index"])
            if pf_detail_mode == "critical":
                selected_times = {critical_time: "critical_time"}
                selected_policy = "critical_time_only"
                dataset_view = "PF_CRITICAL_STATE"
            else:
                selected_times = _selected_sampled_times(scenario, scenario_all_injections, timestep_results, critical_time)
                selected_policy = "sampled_critical_peak_ev_peak_base_seeded_boundary_proxy"
                dataset_view = "PF_SAMPLED_TIME_SLICE"
            for selected_time, selected_reason in selected_times.items():
                selected_injections = scenario_all_injections[scenario_all_injections["time_index"].eq(int(selected_time))].copy()
                pf_detail = _run_single_pf(
                    area_nodes,
                    area_edges,
                    selected_injections,
                    transformer_kva,
                    source_vm_pu=source_vm_pu,
                    return_details=True,
                    scenario_id=scenario_id,
                    secondary_area_id=area_id,
                    time_index=int(selected_time),
                    pf_mode_used=scenario_pf_mode,
                    critical_time_index=critical_time,
                    critical_reason="max_stress_score",
                    selected_time_policy=selected_policy,
                    selected_time_reason=selected_reason,
                    pf_dataset_view=dataset_view,
                    area_offset=area_offset,
                    shard_id=shard_id,
                    worker_id=worker_id,
                )
                if bool(pf_detail.get("converged")):
                    node_detail_rows.extend(pf_detail.get("pf_node_labels", []))
                    edge_detail_rows.extend(pf_detail.get("pf_edge_labels", []))
        qa_row = qa_by_area.get(area_id, {})
        caveat_flags = []
        if candidate_by_area.get(area_id, {}).get("pylovo_backbone_used_as_prior"):
            caveat_flags.append("pylovo_backbone_prior_used")
        if bool(qa_row.get("visual_warning", False)):
            caveat_flags.append("visual_warning")
        row = {
            "graph_id": _graph_id(scenario_id, int(worst["time_index"])) if worst.get("time_index") is not None else scenario_id,
            "scenario_id": scenario["scenario_id"],
            "secondary_area_id": area_id,
            "area_offset": area_offset,
            "shard_id": shard_id,
            "worker_id": worker_id,
            "primary_class": worst.get("primary_class"),
            "voltage_tier": worst.get("voltage_tier"),
            "line_tier": worst.get("line_tier"),
            "trafo_tier": worst.get("trafo_tier"),
            "transformer_tier": worst.get("trafo_tier"),
            "overall_tier": worst.get("overall_tier"),
            "stress_score": worst.get("stress_score"),
            "v_min_pu": worst.get("v_min_pu"),
            "v_max_pu": worst.get("v_max_pu"),
            "max_line_loading_percent": worst.get("max_line_loading_percent"),
            "max_trafo_loading_percent": worst.get("max_trafo_loading_percent"),
            "total_loss_kw": worst.get("total_loss_kw"),
            "voltage_margin": worst.get("margin_v_under"),
            "line_margin": worst.get("margin_line"),
            "trafo_margin": worst.get("margin_trafo"),
            "thermal_margin": min(_safe_float(worst.get("margin_line"), np.nan), _safe_float(worst.get("margin_trafo"), np.nan)),
            "critical_element_type": worst.get("critical_element_type"),
            "critical_element_id": worst.get("critical_element_id"),
            "critical_edge_id": worst.get("critical_element_id") if str(worst.get("critical_element_type")) == "line" else None,
            "critical_node_id": worst.get("v_min_bus_id"),
            "v_min_bus_id": worst.get("v_min_bus_id"),
            "v_max_bus_id": worst.get("v_max_bus_id"),
            "critical_time_index": worst.get("time_index"),
            "pf_mode_requested": pf_mode,
            "pf_mode_used": scenario_pf_mode,
            "pf_step_count": int(len(timestep_results)),
            "source_vm_pu": source_vm_pu,
            "pf_converged": bool(worst.get("pf_converged")),
            "time_index": worst.get("time_index"),
            "scenario_family": scenario["scenario_family"],
            "admd_mode": scenario.get("admd_mode"),
            "admd_kw_per_customer": _safe_float(scenario.get("admd_kw_per_customer"), 0.0),
            "sensitivity_only": bool(scenario.get("sensitivity_only", False)),
            "production_proxy": bool(scenario["production_proxy"]),
            "stress_training": bool(scenario["stress_training"]),
            "synthetic_stress": bool(scenario["synthetic_stress"]),
            "synthetic_ev_session": bool(scenario["synthetic_ev_session"]),
            "scenario_generation_suite": scenario.get("scenario_generation_suite", "legacy"),
            "boundary_target": bool(scenario.get("boundary_target", False)),
            "target_overall_tier": scenario.get("target_overall_tier"),
            "target_subtier": scenario.get("target_subtier"),
            "stress_ladder_step": int(_safe_float(scenario.get("stress_ladder_step"), 0.0)),
            "scenario_seed": int(_safe_float(scenario.get("scenario_seed"), 0.0)),
            "synthetic_terminal_fraction": _safe_float(scenario.get("synthetic_terminal_fraction"), 0.0),
            "max_synthetic_terminals": int(_safe_float(scenario.get("max_synthetic_terminals"), 0.0)),
            "synthetic_kw_per_terminal": _safe_float(scenario.get("synthetic_kw_per_terminal"), 0.0),
            "synthetic_ev_selection_policy": scenario.get("synthetic_ev_selection_policy"),
            "ev_profile_variant": scenario.get("ev_profile_variant"),
            "stop_if_overall_tier_at_least": scenario.get("stop_if_overall_tier_at_least"),
            "boundary_target_hit": (
                bool(
                    str(worst.get("overall_tier")).lower() == str(scenario.get("target_overall_tier")).lower()
                    or str(worst.get("voltage_tier")).lower() == str(scenario.get("target_subtier")).lower()
                    or str(worst.get("line_tier")).lower() == str(scenario.get("target_subtier")).lower()
                    or str(worst.get("trafo_tier")).lower() == str(scenario.get("target_subtier")).lower()
                )
                if bool(scenario.get("boundary_target", False))
                else None
            ),
            "visual_hard": bool(qa_row.get("visual_hard", False)),
            "visual_review_status": str(visual_review_status or "unknown"),
            "visual_waiver_applied": bool(visual_waiver_applied),
            "density_hard": bool(qa_row.get("density_hard", False)),
            "topology_hard": bool(qa_row.get("topology_hard", False)),
            "production_base_invalid": bool(candidate_by_area.get(area_id, {}).get("production_base_invalid", False)),
            "caveat_flags": ";".join(caveat_flags),
            "pf_error": worst.get("pf_error"),
            "force_classification_infeasible": bool(force_infeasible),
        }
        label_rows.append(row)
        if row["critical_element_id"]:
            critical_rows.append(
                {
                    "scenario_id": row["scenario_id"],
                    "secondary_area_id": area_id,
                    "critical_time_index": row["critical_time_index"],
                    "critical_element_type": row["critical_element_type"],
                    "critical_element_id": row["critical_element_id"],
                    "stress_score": row["stress_score"],
                    "primary_class": row["primary_class"],
                }
            )
        converged_steps = sum(1 for item in timestep_results if bool(item.get("pf_converged")))
        _progress_log(
            f"scenario {scenario_index}/{len(manifest)} done in {_format_duration(time.perf_counter() - scenario_start)}; "
            f"class={row['primary_class']}, converged_steps={converged_steps}/{len(timestep_results)}, "
            f"worst_v={row.get('v_min_pu')}, max_line={row.get('max_line_loading_percent')}; "
            f"{_eta_text(pf_start, completed_pf_runs, total_pf_runs)}"
        )
        _write_partials(scenario_id)

    labels = pd.DataFrame(label_rows)
    base_bad_areas = set(
        labels[
            labels["scenario_family"].eq("production_base_no_ev")
            & labels["primary_class"].isin(["VIOLATION", "INFEASIBLE"])
        ]["secondary_area_id"].astype(str)
    )
    if base_bad_areas:
        labels.loc[labels["secondary_area_id"].astype(str).isin(base_bad_areas), "production_base_invalid"] = True
    valid_pairs = labels.apply(_valid_for_gnn, axis=1)
    labels["label_valid_for_gnn"] = [item[0] for item in valid_pairs]
    labels["reason_if_not_valid"] = [item[1] for item in valid_pairs]
    labels["invalid_reason"] = labels["reason_if_not_valid"]
    labels["leakage_status"] = "not_audited"
    labels = stamp_class_policy(labels)

    per_step = stamp_class_policy(pd.DataFrame(step_rows))
    margin_columns = [
        "scenario_id",
        "secondary_area_id",
        "time_index",
        "pf_converged",
        "primary_class",
        "primary_class_canonical",
        "primary_subclass",
        "class_policy_version",
        "overall_tier",
        "stress_score",
        "v_min_pu",
        "v_max_pu",
        "v_min_bus_id",
        "v_max_bus_id",
        "max_line_loading_percent",
        "max_trafo_loading_percent",
        "pf_mode_used",
        "margin_v_under",
        "margin_v_over",
        "margin_line",
        "margin_trafo",
        "canonical_margin_v_under",
        "canonical_margin_v_over",
        "canonical_margin_line",
        "canonical_margin_trafo",
    ]
    margins = per_step[[column for column in margin_columns if column in per_step.columns]].copy()
    critical = pd.DataFrame(critical_rows)
    node_details = pd.DataFrame(node_detail_rows, columns=PF_NODE_LABEL_COLUMNS)
    edge_details = pd.DataFrame(edge_detail_rows, columns=PF_EDGE_LABEL_COLUMNS)
    if not node_details.empty:
        node_details["class_policy_version"] = CLASS_POLICY_VERSION
    if not edge_details.empty:
        edge_details["class_policy_version"] = CLASS_POLICY_VERSION
    if pf_detail_mode != "none":
        node_details = _finalize_detail_validity(node_details, labels, "node")
        edge_details = _finalize_detail_validity(edge_details, labels, "edge")
    boundary_ladder = _build_boundary_ladder_summary(labels)
    _progress_log(f"writing PF label parquet outputs -> {label_root}")
    labels.to_parquet(label_root / "labels.parquet", index=False)
    per_step.to_parquet(label_root / "per_step_summary.parquet", index=False)
    margins.to_parquet(label_root / "timeseries_margins.parquet", index=False)
    critical.to_parquet(label_root / "critical_events.parquet", index=False)
    if not boundary_ladder.empty:
        boundary_ladder.to_parquet(label_root / "boundary_ladder_summary.parquet", index=False)
    canary_balance_outputs = write_canary_balance_artifacts(labels, label_root)
    if pf_detail_mode != "none":
        if pf_detail_mode == "all" and not node_details.empty:
            node_details.to_parquet(label_root / "pf_node_labels.parquet", index=False, partition_cols=["secondary_area_id"])
            edge_details.to_parquet(label_root / "pf_edge_labels.parquet", index=False, partition_cols=["secondary_area_id"])
        else:
            node_details.to_parquet(label_root / "pf_node_labels.parquet", index=False)
            edge_details.to_parquet(label_root / "pf_edge_labels.parquet", index=False)

    report = {
        "artifact": "pylovo_backbone_uprn_simbench_pf_label_factory_report",
        "generated_at_utc": now_utc(),
        "class_policy_version": CLASS_POLICY_VERSION,
        "label_count": int(len(labels)),
        "pf_converged_count": int(labels["pf_converged"].sum()),
        "gnn_valid_label_count": int(labels["label_valid_for_gnn"].sum()),
        "primary_class_distribution": labels["primary_class"].astype(str).value_counts().to_dict(),
        "primary_class_canonical_distribution": labels["primary_class_canonical"].astype(str).value_counts().to_dict(),
        "primary_subclass_distribution": labels["primary_subclass"].astype(str).value_counts().to_dict(),
        "canonical_policy_disagreement_count": int(labels["canonical_policy_disagrees"].fillna(False).astype(bool).sum()),
        "production_proxy_class_distribution": labels[labels["production_proxy"]]["primary_class"].astype(str).value_counts().to_dict(),
        "stress_training_class_distribution": labels[labels["stress_training"]]["primary_class"].astype(str).value_counts().to_dict(),
        "pf_mode_requested": pf_mode,
        "pf_detail_mode": pf_detail_mode,
        "pf_node_label_rows": int(len(node_details)),
        "pf_edge_label_rows": int(len(edge_details)),
        "pf_node_dataset_view_distribution": node_details.get("pf_dataset_view", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "pf_edge_dataset_view_distribution": edge_details.get("pf_dataset_view", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "boundary_ladder_summary_rows": int(len(boundary_ladder)),
        "class_distribution_artifacts": {key: str(value) for key, value in canary_balance_outputs.items()},
        "source_vm_pu": source_vm_pu,
        "visual_review_status": str(visual_review_status or "unknown"),
        "visual_waiver_applied": bool(visual_waiver_applied),
        "pf_mode_used_distribution": labels["pf_mode_used"].astype(str).value_counts().to_dict(),
        "scenario_generation_suite_distribution": labels.get("scenario_generation_suite", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "target_subtier_distribution": labels.get("target_subtier", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "boundary_target_hit_distribution": labels[labels.get("boundary_target", pd.Series(dtype=bool)).fillna(False).astype(bool)]["boundary_target_hit"].astype(str).value_counts().to_dict()
        if "boundary_target" in labels.columns and "boundary_target_hit" in labels.columns
        else {},
        "production_base_no_ev_results": labels[labels["scenario_family"].eq("production_base_no_ev")][
            ["secondary_area_id", "primary_class", "v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent", "production_base_invalid", "pf_mode_used"]
        ].to_dict("records"),
        "visual_hard_count": int(labels.drop_duplicates("secondary_area_id")["visual_hard"].sum()),
        "density_hard_count": int(labels.drop_duplicates("secondary_area_id")["density_hard"].sum()),
        "topology_hard_count": int(labels.drop_duplicates("secondary_area_id")["topology_hard"].sum()),
    }
    write_json(label_root / "pf_label_factory_report.json", report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench PF Labels",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Labels: `{report['label_count']}`",
        f"- PF converged: `{report['pf_converged_count']}`",
        f"- GNN-valid: `{report['gnn_valid_label_count']}`",
        f"- Class distribution: `{report['primary_class_distribution']}`",
        f"- Production proxy: `{report['production_proxy_class_distribution']}`",
        f"- Stress training: `{report['stress_training_class_distribution']}`",
        f"- PF mode requested: `{report['pf_mode_requested']}`",
        f"- PF mode used: `{report['pf_mode_used_distribution']}`",
        f"- PF detail mode: `{report['pf_detail_mode']}`",
        f"- PF node label rows: `{report['pf_node_label_rows']}`",
        f"- PF edge label rows: `{report['pf_edge_label_rows']}`",
        f"- PF node dataset views: `{report['pf_node_dataset_view_distribution']}`",
        f"- Boundary ladder summary rows: `{report['boundary_ladder_summary_rows']}`",
        f"- Target subtier distribution: `{report['target_subtier_distribution']}`",
        f"- Boundary target hits: `{report['boundary_target_hit_distribution']}`",
        f"- Source vm pu: `{report['source_vm_pu']}`",
        f"- Visual review status: `{report['visual_review_status']}`",
        "",
        "## Production Base No EV",
        "",
        "| Area | Class | V min | Max line % | Max trafo % | Base invalid | PF mode |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for item in report["production_base_no_ev_results"]:
        lines.append(
            f"| `{item['secondary_area_id']}` | `{item['primary_class']}` | {item['v_min_pu']} | "
            f"{item['max_line_loading_percent']} | {item['max_trafo_loading_percent']} | `{item['production_base_invalid']}` | `{item.get('pf_mode_used')}` |"
        )
    (label_root / "pf_label_factory_report.md").write_text("\n".join(lines), encoding="utf-8")
    prefix = _report_prefix(label_root)
    if "fix1" in prefix:
        write_admd_sensitivity_report(labels, prefix)
    _progress_log(
        f"PF labels complete in {_format_duration(time.perf_counter() - pf_start)}; "
        f"labels={len(labels)}, converged={int(labels['pf_converged'].sum())}/{len(labels)}, "
        f"gnn_valid={int(labels['label_valid_for_gnn'].sum())}"
    )
    return {
        "labels": labels,
        "per_step_summary": per_step,
        "timeseries_margins": margins,
        "critical_events": critical,
        "pf_node_labels": node_details,
        "pf_edge_labels": edge_details,
        "boundary_ladder_summary": boundary_ladder,
        "report": report,
    }


if __name__ == "__main__":
    run_pf_labels()
