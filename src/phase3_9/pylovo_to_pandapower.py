"""Pandapower builder for converted PyLoVo-backed Phase 3.9 candidates."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pandapower as pp

from src.phase3_9.pylovo_to_phase39_schema import (
    ELECTRICAL_TRUTH_STATUS,
    OUTPUT_CANDIDATES,
    OUTPUT_DEMAND_EVIDENCE,
    OUTPUT_EDGES,
    OUTPUT_NODES,
    OUTPUT_UNREPRESENTED_DEMAND,
    PHASE39_ROOT,
    PILOT_ROOT,
    TRANSFORMER_TYPE_ID,
    json_safe,
    write_json,
)


BASE_RESULTS_PARQUET = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_BASE_RESULTS_NAME",
    "pylovo_backed_base_powerflow_results.parquet",
)
BASE_REPORT_MD = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_BASE_REPORT_MD_NAME",
    "pylovo_backed_base_powerflow_report.md",
)
BASE_REPORT_JSON = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_BASE_REPORT_JSON_NAME",
    "pylovo_backed_base_powerflow_report.json",
)
NET_DIR = Path(os.environ.get("PHASE39_PYLOVO_NET_DIR", str(PILOT_ROOT / "pandapower_nets"))).resolve()
TOPOLOGY_QA_JSON = PHASE39_ROOT / f"{os.environ.get('PHASE39_PYLOVO_REPORT_PREFIX', 'pylovo_backed')}_topology_qa_report.json"

V_MIN_HARD_PU = 0.94
V_MAX_HARD_PU = 1.10
MAX_LINE_LOADING_PERCENT = 100.0
MAX_TRAFO_LOADING_PERCENT = 100.0

TRANSFORMER_PARAMS = {
    "transformer_type_id": TRANSFORMER_TYPE_ID,
    "sn_mva": 0.630,
    "vn_hv_kv": 11.0,
    "vn_lv_kv": 0.4,
    "vk_percent": 4.0,
    "vkr_percent": 1.5,
    "pfe_kw": 0.95,
    "i0_percent": 1.5,
    "vector_group": "Dyn11",
    "shift_degree": 30,
    "tap_side": "hv",
    "tap_neutral": 0,
    "tap_min": -2,
    "tap_max": 2,
    "tap_step_percent": 2.5,
    "tap_pos": 0,
    "rating_source": "pylovo_adapter_single_630kva_assumption",
}


def build_and_run_pylovo_backed_powerflows() -> pd.DataFrame:
    """Build pandapower nets for every converted PyLoVo-backed candidate."""

    nodes = pd.read_parquet(OUTPUT_NODES)
    edges = pd.read_parquet(OUTPUT_EDGES)
    candidates = pd.read_parquet(OUTPUT_CANDIDATES)
    demands = pd.read_parquet(OUTPUT_DEMAND_EVIDENCE)
    NET_DIR.mkdir(parents=True, exist_ok=True)

    topology_qa_pass_by_candidate = load_topology_qa_pass_map()
    rows: list[dict[str, Any]] = []
    unrepresented_rows: list[dict[str, Any]] = []
    for candidate in candidates.to_dict(orient="records"):
        candidate_id = str(candidate["topology_candidate_id"])
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(str(candidate["secondary_area_id"]))].copy()
        net, build_issues, load_audit = build_net(candidate, candidate_nodes, candidate_edges, candidate_demands)
        result = run_base_powerflow(
            candidate,
            net,
            build_issues,
            load_audit,
            topology_qa_pass=topology_qa_pass_by_candidate.get(candidate_id, False),
        )
        rows.append(result)
        unrepresented_rows.extend(load_audit["unrepresented_demands"])
        safe_name = safe_filename(candidate_id)
        pp.to_pickle(net, str(NET_DIR / f"{safe_name}.p"))
        try:
            pp.to_json(net, str(NET_DIR / f"{safe_name}.json"))
        except Exception:
            pass

    results = pd.DataFrame(rows)
    results.to_parquet(BASE_RESULTS_PARQUET, index=False)
    unrepresented_df = pd.DataFrame(
        unrepresented_rows,
        columns=[
            "topology_candidate_id",
            "secondary_area_id",
            "demand_point_id",
            "demand_type",
            "p_base_kw",
            "q_base_kvar",
            "review_required",
            "review_reason",
            "production_eligible",
            "unrepresented_reason",
            "load_bus_id",
            "load_bus_reachable",
            "source_class",
        ],
    )
    unrepresented_df.to_parquet(OUTPUT_UNREPRESENTED_DEMAND, index=False)
    report = build_base_pf_report(results)
    write_json(BASE_REPORT_JSON, report)
    BASE_REPORT_MD.write_text(render_base_pf_markdown(report), encoding="utf-8")
    return results


def build_net(
    candidate: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Create a pandapower net for one converted candidate."""

    candidate_id = str(candidate["topology_candidate_id"])
    net = pp.create_empty_network(name=candidate_id, sn_mva=1.0)
    bus_lookup: dict[str, int] = {}
    build_issues: list[dict[str, Any]] = []
    for node in nodes.to_dict(orient="records"):
        node_id = str(node["electrical_node_id"])
        try:
            bus_idx = pp.create_bus(
                net,
                vn_kv=float(node["vn_kv"]),
                name=node_id,
                geodata=(float(node["x"]), float(node["y"])),
            )
        except Exception as exc:
            build_issues.append(issue("bus_create_failed", node_id, "bus", str(exc)))
            continue
        bus_lookup[node_id] = int(bus_idx)
        for column in [
            "electrical_node_id",
            "secondary_area_id",
            "topology_candidate_id",
            "bus_role",
            "source_class",
            "truth_status",
            "geometry_source",
            "linked_demand_point_id",
        ]:
            net.bus.loc[bus_idx, column] = node.get(column)

    mv_nodes = nodes[nodes["bus_role"].astype(str).eq("mv_anchor")]
    if mv_nodes.empty:
        build_issues.append(issue("missing_mv_anchor", candidate_id, "network"))
    else:
        mv_node_id = str(mv_nodes.iloc[0]["electrical_node_id"])
        if mv_node_id in bus_lookup:
            pp.create_ext_grid(net, bus=bus_lookup[mv_node_id], vm_pu=1.0, name=f"ext_grid:{mv_node_id}")

    for edge in edges.to_dict(orient="records"):
        element_type = str(edge.get("element_type") or "")
        if element_type in {"line", "service"}:
            create_line(net, edge, bus_lookup, build_issues)
        elif element_type == "transformer":
            create_transformer(net, edge, bus_lookup, build_issues)
        else:
            build_issues.append(issue("unknown_edge_element_type", str(edge.get("electrical_edge_id")), element_type))

    reachability = compute_lv_reachability(net)
    load_audit = create_loads(net, nodes, demands, bus_lookup, reachability, build_issues)
    return net, build_issues, load_audit


def create_line(net: Any, edge: dict[str, Any], bus_lookup: dict[str, int], build_issues: list[dict[str, Any]]) -> None:
    edge_id = str(edge["electrical_edge_id"])
    from_bus = bus_lookup.get(str(edge["from_node_id"]))
    to_bus = bus_lookup.get(str(edge["to_node_id"]))
    if from_bus is None or to_bus is None:
        build_issues.append(issue("missing_bus_for_line", edge_id, "line"))
        return
    if not same_voltage(edge.get("from_vn_kv"), edge.get("to_vn_kv")):
        build_issues.append(issue("mixed_voltage_line_or_service", edge_id, "line"))
        return
    length_km = positive_float(edge.get("length_km"))
    if length_km is None:
        build_issues.append(issue("nonpositive_line_length", edge_id, "line"))
        return
    max_i_ka = positive_float(edge.get("max_i_ka"))
    if max_i_ka is None:
        build_issues.append(issue("nonpositive_line_max_i_ka", edge_id, "line"))
        return
    idx = pp.create_line_from_parameters(
        net,
        from_bus=from_bus,
        to_bus=to_bus,
        length_km=length_km,
        r_ohm_per_km=float(edge["r_ohm_per_km"]),
        x_ohm_per_km=float(edge["x_ohm_per_km"]),
        c_nf_per_km=0.0,
        max_i_ka=max_i_ka,
        name=edge_id,
        type=str(edge.get("installation_type") or "underground"),
    )
    annotate(net.line, idx, edge)


def create_transformer(net: Any, edge: dict[str, Any], bus_lookup: dict[str, int], build_issues: list[dict[str, Any]]) -> None:
    edge_id = str(edge["electrical_edge_id"])
    hv_bus = bus_lookup.get(str(edge["from_node_id"]))
    lv_bus = bus_lookup.get(str(edge["to_node_id"]))
    if hv_bus is None or lv_bus is None:
        build_issues.append(issue("missing_bus_for_transformer", edge_id, "transformer"))
        return
    if str(edge.get("transformer_type_id")) != TRANSFORMER_TYPE_ID:
        build_issues.append(issue("unexpected_transformer_type_id", edge_id, "transformer"))
        return
    if not transformer_voltage_ok(edge.get("from_vn_kv"), edge.get("to_vn_kv")):
        build_issues.append(issue("invalid_transformer_voltage_transition", edge_id, "transformer"))
        return
    idx = pp.create_transformer_from_parameters(
        net,
        hv_bus=hv_bus,
        lv_bus=lv_bus,
        sn_mva=float(TRANSFORMER_PARAMS["sn_mva"]),
        vn_hv_kv=float(TRANSFORMER_PARAMS["vn_hv_kv"]),
        vn_lv_kv=float(TRANSFORMER_PARAMS["vn_lv_kv"]),
        vk_percent=float(TRANSFORMER_PARAMS["vk_percent"]),
        vkr_percent=float(TRANSFORMER_PARAMS["vkr_percent"]),
        pfe_kw=float(TRANSFORMER_PARAMS["pfe_kw"]),
        i0_percent=float(TRANSFORMER_PARAMS["i0_percent"]),
        vector_group=str(TRANSFORMER_PARAMS["vector_group"]),
        shift_degree=int(TRANSFORMER_PARAMS["shift_degree"]),
        tap_side=str(TRANSFORMER_PARAMS["tap_side"]),
        tap_neutral=int(TRANSFORMER_PARAMS["tap_neutral"]),
        tap_min=int(TRANSFORMER_PARAMS["tap_min"]),
        tap_max=int(TRANSFORMER_PARAMS["tap_max"]),
        tap_step_percent=float(TRANSFORMER_PARAMS["tap_step_percent"]),
        tap_pos=int(TRANSFORMER_PARAMS["tap_pos"]),
        parallel=int(edge.get("transformer_parallel_count") or 1),
        name=edge_id,
    )
    net.trafo.loc[idx, "rating_source"] = str(edge.get("transformer_rating_source") or TRANSFORMER_PARAMS["rating_source"])
    annotate(net.trafo, idx, edge)


def create_loads(
    net: Any,
    nodes: pd.DataFrame,
    demands: pd.DataFrame,
    bus_lookup: dict[str, int],
    reachability: dict[str, Any],
    build_issues: list[dict[str, Any]],
) -> dict[str, Any]:
    unrepresented: list[dict[str, Any]] = []
    load_nodes = nodes[nodes["bus_role"].astype(str).eq("load_bus")]
    node_by_demand: dict[str, dict[str, Any]] = {}
    for node in load_nodes.to_dict(orient="records"):
        demand_id = str(node.get("linked_demand_point_id") or "")
        if demand_id and demand_id not in node_by_demand:
            node_by_demand[demand_id] = node

    represented_load_count = 0
    represented_public_ev_load_count = 0
    represented_p_kw = 0.0
    represented_q_kvar = 0.0
    represented_public_ev_kw = 0.0
    represented_public_ev_kvar = 0.0
    production_eligible_load_count = 0
    production_eligible_p_kw = 0.0
    production_eligible_public_ev_count = 0
    production_eligible_public_ev_kw = 0.0
    production_unrepresented_count = 0
    unreachable_load_bus_count = 0
    unreachable_public_ev_bus_count = 0
    reachable_buses = set(reachability.get("reachable_bus_indices", set()))

    for demand in demands.to_dict(orient="records"):
        demand_id = str(demand.get("demand_point_id") or "")
        p_kw = nonnegative_float(demand.get("p_base_kw"))
        q_kvar = nonnegative_float(demand.get("q_base_kvar"))
        if p_kw == 0 and q_kvar == 0:
            continue
        is_public_ev = str(demand.get("demand_type") or "") == "public_ev"
        is_review_required = bool(demand.get("review_required"))
        production_eligible = not is_review_required
        if production_eligible:
            production_eligible_load_count += 1
            production_eligible_p_kw += p_kw
            if is_public_ev:
                production_eligible_public_ev_count += 1
                production_eligible_public_ev_kw += p_kw
        else:
            unrepresented.append(
                unrepresented_demand_row(
                    demand=demand,
                    node=None,
                    candidate_id=str(net.name),
                    reason="review_required_excluded_from_production_pf",
                    production_eligible=False,
                    load_bus_reachable=False,
                )
            )
            continue

        node = node_by_demand.get(demand_id)
        if node is None:
            production_unrepresented_count += 1
            build_issues.append(issue("missing_load_bus_for_production_demand", demand_id, "load"))
            unrepresented.append(
                unrepresented_demand_row(
                    demand=demand,
                    node=None,
                    candidate_id=str(net.name),
                    reason="missing_load_bus_for_production_demand",
                    production_eligible=True,
                    load_bus_reachable=False,
                )
            )
            continue

        node_id = str(node["electrical_node_id"])
        bus = bus_lookup.get(node_id)
        if bus is None:
            production_unrepresented_count += 1
            build_issues.append(issue("missing_bus_for_production_load", node_id, "load"))
            unrepresented.append(
                unrepresented_demand_row(
                    demand=demand,
                    node=node,
                    candidate_id=str(net.name),
                    reason="missing_bus_for_production_load",
                    production_eligible=True,
                    load_bus_reachable=False,
                )
            )
            continue
        if bus not in reachable_buses:
            production_unrepresented_count += 1
            unreachable_load_bus_count += 1
            if is_public_ev:
                unreachable_public_ev_bus_count += 1
            build_issues.append(issue("unreachable_production_load_bus", node_id, "load", demand_id))
            unrepresented.append(
                unrepresented_demand_row(
                    demand=demand,
                    node=node,
                    candidate_id=str(net.name),
                    reason="unreachable_production_load_bus",
                    production_eligible=True,
                    load_bus_reachable=False,
                )
            )
            continue
        idx = pp.create_load(net, bus=bus, p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0, name=f"load:{demand_id}")
        net.load.loc[idx, "demand_point_id"] = demand_id
        net.load.loc[idx, "demand_type"] = str(demand.get("demand_type") or "")
        net.load.loc[idx, "source_class"] = str(demand.get("source_class") or "phase3_9_pylovo_backed_demand")
        net.load.loc[idx, "production_eligible"] = True
        represented_load_count += 1
        represented_p_kw += p_kw
        represented_q_kvar += q_kvar
        if is_public_ev:
            represented_public_ev_load_count += 1
            represented_public_ev_kw += p_kw
            represented_public_ev_kvar += q_kvar

    return {
        "represented_load_count": represented_load_count,
        "represented_public_ev_load_count": represented_public_ev_load_count,
        "represented_load_p_kw": represented_p_kw,
        "represented_load_q_kvar": represented_q_kvar,
        "represented_public_ev_p_kw": represented_public_ev_kw,
        "represented_public_ev_q_kvar": represented_public_ev_kvar,
        "production_eligible_load_count": production_eligible_load_count,
        "production_eligible_load_p_kw": production_eligible_p_kw,
        "production_eligible_public_ev_load_count": production_eligible_public_ev_count,
        "production_eligible_public_ev_p_kw": production_eligible_public_ev_kw,
        "number_of_loads_not_represented_in_pf": production_unrepresented_count,
        "unreachable_load_bus_count": unreachable_load_bus_count,
        "unreachable_public_ev_bus_count": unreachable_public_ev_bus_count,
        "excluded_review_load_count": len(unrepresented) - production_unrepresented_count,
        "unrepresented_demands": unrepresented,
        "isolated_bus_count": int(reachability.get("isolated_bus_count", 0)),
        "disconnected_component_count": int(reachability.get("disconnected_component_count", 0)),
        "transformer_lv_bus_id": reachability.get("transformer_lv_bus_id", ""),
    }


def compute_lv_reachability(net: Any) -> dict[str, Any]:
    lv_candidates = net.bus[net.bus.get("bus_role", pd.Series(dtype=object)).astype(str).eq("lv_transformer_bus")]
    if lv_candidates.empty:
        return {
            "reachable_bus_indices": set(),
            "isolated_bus_count": int(len(net.bus)),
            "disconnected_component_count": 0,
            "transformer_lv_bus_id": "",
        }

    lv_bus = int(lv_candidates.index[0])
    adjacency: dict[int, set[int]] = {int(idx): set() for idx in net.bus.index}
    for _, line in net.line.iterrows():
        from_bus = int(line.from_bus)
        to_bus = int(line.to_bus)
        adjacency.setdefault(from_bus, set()).add(to_bus)
        adjacency.setdefault(to_bus, set()).add(from_bus)

    reachable = connected_component(adjacency, lv_bus)
    components = connected_components(adjacency)
    disconnected = [component for component in components if lv_bus not in component]
    lv_node_id = str(net.bus.loc[lv_bus].get("electrical_node_id", net.bus.loc[lv_bus].get("name", "")))
    return {
        "reachable_bus_indices": reachable,
        "isolated_bus_count": int(len(net.bus.index.difference(pd.Index(list(reachable))))),
        "disconnected_component_count": int(len(disconnected)),
        "transformer_lv_bus_id": lv_node_id,
    }


def connected_component(adjacency: dict[int, set[int]], start: int) -> set[int]:
    if start not in adjacency:
        return set()
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for neighbour in adjacency.get(current, set()):
            if neighbour in seen:
                continue
            seen.add(neighbour)
            stack.append(neighbour)
    return seen


def connected_components(adjacency: dict[int, set[int]]) -> list[set[int]]:
    remaining = set(adjacency)
    components: list[set[int]] = []
    while remaining:
        start = next(iter(remaining))
        component = connected_component(adjacency, start)
        components.append(component)
        remaining -= component
    return components


def unrepresented_demand_row(
    *,
    demand: dict[str, Any],
    node: dict[str, Any] | None,
    candidate_id: str,
    reason: str,
    production_eligible: bool,
    load_bus_reachable: bool,
) -> dict[str, Any]:
    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": str(demand.get("secondary_area_id") or ""),
        "demand_point_id": str(demand.get("demand_point_id") or ""),
        "demand_type": str(demand.get("demand_type") or ""),
        "p_base_kw": nonnegative_float(demand.get("p_base_kw")),
        "q_base_kvar": nonnegative_float(demand.get("q_base_kvar")),
        "review_required": bool(demand.get("review_required")),
        "review_reason": str(demand.get("review_reason") or ""),
        "production_eligible": bool(production_eligible),
        "unrepresented_reason": reason,
        "load_bus_id": str(node.get("electrical_node_id")) if node else "",
        "load_bus_reachable": bool(load_bus_reachable),
        "source_class": str(demand.get("source_class") or ""),
    }


def load_topology_qa_pass_map() -> dict[str, bool]:
    if not TOPOLOGY_QA_JSON.exists():
        return {}
    try:
        report = json.loads(TOPOLOGY_QA_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}

    candidate_ids: set[str] = set()
    failed_candidate_ids: set[str] = set()
    for row in report.get("checks", []):
        candidate_id = str(row.get("topology_candidate_id") or "")
        if not candidate_id:
            continue
        candidate_ids.add(candidate_id)
        if str(row.get("status") or "") == "fail":
            failed_candidate_ids.add(candidate_id)

    for row in report.get("areas", []):
        candidate_id = str(row.get("topology_candidate_id") or "")
        if not candidate_id:
            continue
        candidate_ids.add(candidate_id)
        if row.get("topology_qa_pass") is False:
            failed_candidate_ids.add(candidate_id)

    return {candidate_id: candidate_id not in failed_candidate_ids for candidate_id in candidate_ids}


def run_base_powerflow(
    candidate: dict[str, Any],
    net: Any,
    build_issues: list[dict[str, Any]],
    load_audit: dict[str, Any],
    *,
    topology_qa_pass: bool,
) -> dict[str, Any]:
    candidate_id = str(candidate["topology_candidate_id"])
    area_id = str(candidate["secondary_area_id"])
    voltage_issues = pandapower_voltage_rule_issues(net)
    all_issues = [*build_issues, *voltage_issues]
    retry_trace: list[dict[str, Any]] = []
    converged = False
    pf_failure_reason = issue_reason(all_issues)
    if not all_issues:
        for algorithm, init in [("nr", "auto"), ("nr", "flat"), ("bfsw", "flat"), ("iwamoto_nr", "flat")]:
            status = runpp_attempt(net, algorithm=algorithm, init=init)
            retry_trace.append(status)
            if status["converged"]:
                converged = True
                break
        if not converged:
            pf_failure_reason = "powerflow_not_converged"

    metrics = extract_metrics(net) if converged else empty_metrics()
    threshold_reasons = threshold_failures(metrics) if converged else []
    original_converged = bool(candidate.get("pylovo_pandapower_converged")) if pd.notna(candidate.get("pylovo_pandapower_converged")) else None
    if original_converged is False:
        threshold_reasons.append("original_pylovo_saved_net_nonconverged")
    if threshold_reasons:
        combined_reasons = []
        if pf_failure_reason:
            combined_reasons.append(pf_failure_reason)
        combined_reasons.extend(threshold_reasons)
        pf_failure_reason = ";".join(dict.fromkeys(combined_reasons))

    pf_converged = bool(converged)
    pf_threshold_pass = bool(pf_converged and not threshold_reasons)
    production_eligible = bool(
        int(load_audit.get("production_eligible_load_count", 0)) > 0
        and int(load_audit.get("number_of_loads_not_represented_in_pf", 0)) == 0
    )
    represented_load_count = int(load_audit.get("represented_load_count", 0))
    represented_public_ev_load_count = int(load_audit.get("represented_public_ev_load_count", 0))
    unreachable_load_bus_count = int(load_audit.get("unreachable_load_bus_count", 0))
    unreachable_public_ev_bus_count = int(load_audit.get("unreachable_public_ev_bus_count", 0))

    final_blockers: list[str] = []
    if not topology_qa_pass:
        final_blockers.append("topology_qa_failed")
    if not pf_converged:
        final_blockers.append("powerflow_not_converged")
    if not pf_threshold_pass:
        final_blockers.append("pf_threshold_failed")
    if not production_eligible:
        final_blockers.append("production_eligible_load_not_fully_represented")
    if represented_load_count <= 0:
        final_blockers.append("no_represented_production_load")
    if unreachable_load_bus_count:
        final_blockers.append("unreachable_production_load_bus")
    if unreachable_public_ev_bus_count:
        final_blockers.append("unreachable_production_public_ev_bus")

    final_qa_pass = bool(not final_blockers)
    strict_public_ev_phase4_valid = bool(final_qa_pass and represented_public_ev_load_count > 0)
    failure_parts = []
    if pf_failure_reason:
        failure_parts.extend(str(pf_failure_reason).split(";"))
    failure_parts.extend(final_blockers)
    failure_reason = "" if final_qa_pass else ";".join(dict.fromkeys(part for part in failure_parts if part))
    critical = critical_element(net, metrics, pf_failure_reason or failure_reason, all_issues)
    critical_meta = critical_element_metadata(net, critical)
    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "converged": pf_converged,
        "pf_converged": pf_converged,
        "failure_reason": failure_reason,
        "pf_failure_reason": pf_failure_reason,
        "v_min_pu": metrics["v_min_pu"],
        "v_max_pu": metrics["v_max_pu"],
        "line_loading_max_percent": metrics["line_loading_max_percent"],
        "trafo_loading_max_percent": metrics["trafo_loading_max_percent"],
        "critical_element_type": critical["critical_element_type"],
        "critical_element_id": critical["critical_element_id"],
        "critical_element_source_class": critical["critical_element_source_class"],
        "critical_element_voltage_layer": critical["critical_element_voltage_layer"],
        "critical_element_connector_model": critical_meta["connector_model"],
        "critical_element_selected_cable_type_id": critical_meta["selected_cable_type_id"],
        "critical_element_required_current_ka": critical_meta["required_current_ka"],
        "critical_element_ampacity_margin": critical_meta["ampacity_margin"],
        "critical_element_explanation": critical_meta["explanation"],
        "topology_qa_pass": bool(topology_qa_pass),
        "topology_qa_failed": not bool(topology_qa_pass),
        "pf_threshold_pass": pf_threshold_pass,
        "production_eligible": production_eligible,
        "represented_load_count": represented_load_count,
        "represented_public_ev_load_count": represented_public_ev_load_count,
        "production_eligible_load_count": int(load_audit.get("production_eligible_load_count", 0)),
        "production_eligible_public_ev_load_count": int(load_audit.get("production_eligible_public_ev_load_count", 0)),
        "represented_load_p_kw": float(load_audit.get("represented_load_p_kw", 0.0)),
        "represented_public_ev_p_kw": float(load_audit.get("represented_public_ev_p_kw", 0.0)),
        "production_eligible_load_p_kw": float(load_audit.get("production_eligible_load_p_kw", 0.0)),
        "production_eligible_public_ev_p_kw": float(load_audit.get("production_eligible_public_ev_p_kw", 0.0)),
        "number_of_loads_not_represented_in_pf": int(load_audit.get("number_of_loads_not_represented_in_pf", 0)),
        "excluded_review_load_count": int(load_audit.get("excluded_review_load_count", 0)),
        "unreachable_load_bus_count": unreachable_load_bus_count,
        "unreachable_public_ev_bus_count": unreachable_public_ev_bus_count,
        "isolated_bus_count": int(load_audit.get("isolated_bus_count", 0)),
        "disconnected_component_count": int(load_audit.get("disconnected_component_count", 0)),
        "transformer_lv_bus_id": str(load_audit.get("transformer_lv_bus_id", "")),
        "phase4_valid": final_qa_pass,
        "label_valid_for_phase4_pilot": final_qa_pass,
        "final_qa_pass": final_qa_pass,
        "qa_pass": final_qa_pass,
        "strict_public_ev_phase4_valid": strict_public_ev_phase4_valid,
        "original_pylovo_pandapower_converged": original_converged,
        "retry_trace_json": json.dumps(json_safe(retry_trace)),
        "threshold_v_min_pu": V_MIN_HARD_PU,
        "threshold_v_max_pu": V_MAX_HARD_PU,
        "threshold_line_loading_percent": MAX_LINE_LOADING_PERCENT,
        "threshold_trafo_loading_percent": MAX_TRAFO_LOADING_PERCENT,
    }


def diagnostic_retry_summary(candidate_id: str) -> dict[str, Any]:
    nodes = pd.read_parquet(OUTPUT_NODES)
    edges = pd.read_parquet(OUTPUT_EDGES)
    candidates = pd.read_parquet(OUTPUT_CANDIDATES)
    demands = pd.read_parquet(OUTPUT_DEMAND_EVIDENCE)
    row = candidates[candidates["topology_candidate_id"].astype(str).eq(candidate_id)]
    if row.empty:
        return {"candidate_id": candidate_id, "status": "missing_candidate"}
    candidate = row.iloc[0].to_dict()
    candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
    candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
    candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(str(candidate["secondary_area_id"]))].copy()
    net, build_issues, load_audit = build_net(candidate, candidate_nodes, candidate_edges, candidate_demands)
    attempts = []
    for algorithm, init, tolerance_mva, max_iteration in [
        ("nr", "flat", 1e-8, 50),
        ("nr", "dc", 1e-7, 80),
        ("bfsw", "flat", 1e-7, 80),
        ("iwamoto_nr", "flat", 1e-7, 80),
    ]:
        attempts.append(
            runpp_attempt(
                net,
                algorithm=algorithm,
                init=init,
                tolerance_mva=tolerance_mva,
                max_iteration=max_iteration,
            )
        )
        if attempts[-1]["converged"]:
            break
    return {
        "candidate_id": candidate_id,
        "build_issue_count": len(build_issues),
        "build_issues": build_issues,
        "load_audit": {key: value for key, value in load_audit.items() if key != "unrepresented_demands"},
        "attempts": attempts,
        "diagnostic_converged": any(item["converged"] for item in attempts),
        "diagnostic_metrics": extract_metrics(net) if getattr(net, "converged", False) else empty_metrics(),
        "diagnostic_only_not_a_qa_pass": True,
    }


def runpp_attempt(
    net: Any,
    *,
    algorithm: str,
    init: str,
    tolerance_mva: float = 1e-8,
    max_iteration: int = 50,
) -> dict[str, Any]:
    try:
        pp.runpp(
            net,
            algorithm=algorithm,
            init=init,
            max_iteration=max_iteration,
            tolerance_mva=tolerance_mva,
            calculate_voltage_angles=False,
            enforce_q_lims=False,
            numba=False,
        )
        return {
            "algorithm": algorithm,
            "init": init,
            "tolerance_mva": tolerance_mva,
            "max_iteration": max_iteration,
            "converged": bool(getattr(net, "converged", False)),
            "error": "",
        }
    except Exception as exc:
        return {
            "algorithm": algorithm,
            "init": init,
            "tolerance_mva": tolerance_mva,
            "max_iteration": max_iteration,
            "converged": False,
            "error": f"{type(exc).__name__}:{exc}",
        }


def pandapower_voltage_rule_issues(net: Any) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for idx, line in net.line.iterrows():
        from_vn = float(net.bus.loc[line.from_bus, "vn_kv"])
        to_vn = float(net.bus.loc[line.to_bus, "vn_kv"])
        if abs(from_vn - to_vn) > 1e-6:
            issues.append(issue("pandapower_line_mixed_voltage", str(line.get("electrical_edge_id", idx)), "line"))
    for idx, trafo in net.trafo.iterrows():
        hv_vn = float(net.bus.loc[trafo.hv_bus, "vn_kv"])
        lv_vn = float(net.bus.loc[trafo.lv_bus, "vn_kv"])
        if not transformer_voltage_ok(hv_vn, lv_vn):
            issues.append(issue("pandapower_trafo_invalid_voltage_transition", str(trafo.get("electrical_edge_id", idx)), "transformer"))
    return issues


def extract_metrics(net: Any) -> dict[str, float | None]:
    metrics = empty_metrics()
    if hasattr(net, "res_bus") and not net.res_bus.empty and "vm_pu" in net.res_bus:
        vm = pd.to_numeric(net.res_bus["vm_pu"], errors="coerce").dropna()
        if not vm.empty:
            metrics["v_min_pu"] = float(vm.min())
            metrics["v_max_pu"] = float(vm.max())
    if hasattr(net, "res_line") and not net.res_line.empty and "loading_percent" in net.res_line:
        loading = pd.to_numeric(net.res_line["loading_percent"], errors="coerce").dropna()
        if not loading.empty:
            metrics["line_loading_max_percent"] = float(loading.max())
    if hasattr(net, "res_trafo") and not net.res_trafo.empty and "loading_percent" in net.res_trafo:
        loading = pd.to_numeric(net.res_trafo["loading_percent"], errors="coerce").dropna()
        if not loading.empty:
            metrics["trafo_loading_max_percent"] = float(loading.max())
    return metrics


def empty_metrics() -> dict[str, float | None]:
    return {
        "v_min_pu": None,
        "v_max_pu": None,
        "line_loading_max_percent": None,
        "trafo_loading_max_percent": None,
    }


def threshold_failures(metrics: dict[str, float | None]) -> list[str]:
    reasons: list[str] = []
    if metrics["v_min_pu"] is None or metrics["v_min_pu"] < V_MIN_HARD_PU:
        reasons.append("v_min_below_hard_threshold")
    if metrics["v_max_pu"] is None or metrics["v_max_pu"] > V_MAX_HARD_PU:
        reasons.append("v_max_above_hard_threshold")
    if metrics["line_loading_max_percent"] is not None and metrics["line_loading_max_percent"] > MAX_LINE_LOADING_PERCENT:
        reasons.append("line_loading_above_base_threshold")
    if metrics["trafo_loading_max_percent"] is not None and metrics["trafo_loading_max_percent"] > MAX_TRAFO_LOADING_PERCENT:
        reasons.append("trafo_loading_above_base_threshold")
    return reasons


def critical_element(net: Any, metrics: dict[str, float | None], failure_reason: str, issues: list[dict[str, Any]]) -> dict[str, str]:
    if issues:
        item = issues[0]
        return {
            "critical_element_type": str(item.get("element_type", "")),
            "critical_element_id": str(item.get("element_id", "")),
            "critical_element_source_class": str(item.get("source_class", "")),
            "critical_element_voltage_layer": str(item.get("voltage_layer", "")),
        }
    if "line_loading" in failure_reason and hasattr(net, "res_line") and not net.res_line.empty:
        idx = pd.to_numeric(net.res_line["loading_percent"], errors="coerce").idxmax()
        row = net.line.loc[idx]
        return {
            "critical_element_type": "line",
            "critical_element_id": str(row.get("electrical_edge_id", row.get("name", idx))),
            "critical_element_source_class": str(row.get("source_class", "")),
            "critical_element_voltage_layer": "LV",
        }
    if "trafo_loading" in failure_reason and hasattr(net, "res_trafo") and not net.res_trafo.empty:
        idx = pd.to_numeric(net.res_trafo["loading_percent"], errors="coerce").idxmax()
        row = net.trafo.loc[idx]
        return {
            "critical_element_type": "transformer",
            "critical_element_id": str(row.get("electrical_edge_id", row.get("name", idx))),
            "critical_element_source_class": str(row.get("source_class", "")),
            "critical_element_voltage_layer": "MV/LV",
        }
    if ("v_min" in failure_reason or "v_max" in failure_reason) and hasattr(net, "res_bus") and not net.res_bus.empty:
        idx = pd.to_numeric(net.res_bus["vm_pu"], errors="coerce").idxmin()
        row = net.bus.loc[idx]
        vn = float(row.get("vn_kv", 0.4))
        return {
            "critical_element_type": "bus",
            "critical_element_id": str(row.get("electrical_node_id", row.get("name", idx))),
            "critical_element_source_class": str(row.get("source_class", "")),
            "critical_element_voltage_layer": "LV" if vn < 1.0 else "MV",
        }
    return {
        "critical_element_type": "network" if failure_reason else "",
        "critical_element_id": str(getattr(net, "name", "")) if failure_reason else "",
        "critical_element_source_class": "",
        "critical_element_voltage_layer": "",
    }


def critical_element_metadata(net: Any, critical: dict[str, str]) -> dict[str, Any]:
    element_id = str(critical.get("critical_element_id") or "")
    if not element_id or not hasattr(net, "line") or net.line.empty:
        return {
            "connector_model": "",
            "selected_cable_type_id": "",
            "required_current_ka": None,
            "ampacity_margin": None,
            "explanation": "",
        }

    matches = net.line[net.line.get("electrical_edge_id", pd.Series(dtype=object)).astype(str).eq(element_id)]
    if matches.empty:
        return {
            "connector_model": "",
            "selected_cable_type_id": "",
            "required_current_ka": None,
            "ampacity_margin": None,
            "explanation": "",
        }
    row = matches.iloc[0]
    source_class = str(row.get("source_class") or "")
    connector_model = str(row.get("connector_model") or "")
    required_current = positive_float(row.get("required_current_ka"))
    ampacity = row.get("ampacity_margin")
    ampacity_margin = float(ampacity) if pd.notna(ampacity) else None
    if "transformer_to_feeder" in source_class:
        explanation = (
            f"critical transformer-to-feeder connector is modelled as {connector_model or 'unspecified'} "
            f"with selected cable {row.get('selected_cable_type_id') or row.get('cable_type_id')}; "
            f"required current {required_current or 0.0:.4f} kA and ampacity margin "
            f"{ampacity_margin:.3f}" if ampacity_margin is not None else
            "critical transformer-to-feeder connector has missing ampacity metadata and requires review"
        )
    elif "service_connector" in source_class:
        explanation = (
            f"critical service/PCC connector is {row.get('service_connector_class') or connector_model or 'unspecified'} "
            f"with service length {row.get('service_connector_length_m')} m and selected cable "
            f"{row.get('selected_cable_type_id') or row.get('cable_type_id')}"
        )
    else:
        explanation = ""
    return {
        "connector_model": connector_model,
        "selected_cable_type_id": str(row.get("selected_cable_type_id") or row.get("cable_type_id") or ""),
        "required_current_ka": required_current,
        "ampacity_margin": ampacity_margin,
        "explanation": explanation,
    }


def build_base_pf_report(results: pd.DataFrame) -> dict[str, Any]:
    if results.empty:
        counts = {
            "candidate_count": 0,
            "converted_net_converged_count": 0,
            "topology_qa_pass_count": 0,
            "pf_threshold_pass_count": 0,
            "qa_pass_count": 0,
            "phase4_valid_count": 0,
            "strict_public_ev_phase4_valid_count": 0,
        }
    else:
        counts = {
            "candidate_count": int(len(results)),
            "converted_net_converged_count": int(results["pf_converged"].fillna(False).astype(bool).sum()),
            "topology_qa_pass_count": int(results["topology_qa_pass"].fillna(False).astype(bool).sum()),
            "pf_threshold_pass_count": int(results["pf_threshold_pass"].fillna(False).astype(bool).sum()),
            "qa_pass_count": int(results["qa_pass"].fillna(False).astype(bool).sum()),
            "phase4_valid_count": int(results["phase4_valid"].fillna(False).astype(bool).sum()),
            "strict_public_ev_phase4_valid_count": int(results["strict_public_ev_phase4_valid"].fillna(False).astype(bool).sum()),
        }
    return {
        "artifact": "pylovo_backed_base_powerflow_report",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "truth_statement": ELECTRICAL_TRUTH_STATUS,
        "thresholds": {
            "v_min_pu": V_MIN_HARD_PU,
            "v_max_pu": V_MAX_HARD_PU,
            "line_loading_max_percent": MAX_LINE_LOADING_PERCENT,
            "trafo_loading_max_percent": MAX_TRAFO_LOADING_PERCENT,
        },
        **counts,
        "original_pylovo_nonconverged_areas": results.loc[
            results["original_pylovo_pandapower_converged"].eq(False), "secondary_area_id"
        ].astype(str).tolist() if not results.empty else [],
        "failure_reasons": results["failure_reason"].fillna("").value_counts().to_dict() if not results.empty else {},
        "candidates": results.to_dict(orient="records"),
    }


def render_base_pf_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo-Backed Base Powerflow Report",
        "",
        "Scope: bounded 20-area PyLoVo-backed Phase 3.9 pilot only.",
        "",
        f"- Candidates: {report['candidate_count']}",
        f"- Converted nets converged: {report['converted_net_converged_count']}",
        f"- Topology QA pass: {report.get('topology_qa_pass_count', 0)}",
        f"- PF threshold pass: {report.get('pf_threshold_pass_count', 0)}",
        f"- Final QA pass: {report['qa_pass_count']}",
        f"- Valid for Phase 4 pilot: {report['phase4_valid_count']}",
        f"- Strict public-EV Phase 4 valid: {report.get('strict_public_ev_phase4_valid_count', 0)}",
        f"- Original PyLoVo saved-net nonconverged areas: {len(report['original_pylovo_nonconverged_areas'])}",
        "",
        "## Failure Reasons",
        "",
    ]
    for reason, count in report["failure_reasons"].items():
        label = reason or "none"
        lines.append(f"- `{label}`: {count}")
    lines.extend(
        [
            "",
            "## Candidate Results",
            "",
            "| Candidate | Topology QA | PF converged | PF threshold | Final QA | represented loads | represented public EV | v_min | line max % | Phase4 valid | Failure |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["candidates"]:
        lines.append(
            "| {candidate} | {topology} | {converged} | {pf_threshold} | {qa_pass} | {loads} | {ev_loads} | {vmin} | {line} | {phase4} | {failure} |".format(
                candidate=row["topology_candidate_id"],
                topology=row.get("topology_qa_pass"),
                converged=row.get("pf_converged", row.get("converged")),
                pf_threshold=row.get("pf_threshold_pass"),
                qa_pass=row["qa_pass"],
                loads=row.get("represented_load_count"),
                ev_loads=row.get("represented_public_ev_load_count"),
                vmin=format_metric(row["v_min_pu"]),
                line=format_metric(row["line_loading_max_percent"]),
                phase4=row.get("phase4_valid", row["label_valid_for_phase4_pilot"]),
                failure=row["failure_reason"] or "",
            )
        )
    lines.extend(["", "Nonconvergence and threshold failures are not hidden; original PyLoVo saved-net nonconvergence remains a Phase 4 invalidation signal.", ""])
    return "\n".join(lines)


def annotate(table: pd.DataFrame, idx: int, edge: dict[str, Any]) -> None:
    for column in [
        "electrical_edge_id",
        "secondary_area_id",
        "topology_candidate_id",
        "element_type",
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "geometry_source",
        "candidate_type",
        "cable_type_id",
        "selected_cable_type_id",
        "parallel_count",
        "connector_model",
        "downstream_p_kw",
        "downstream_q_kvar",
        "required_current_ka",
        "ampacity_margin",
        "connected_load_kw",
        "connected_ev_kw",
        "service_connector_length_m",
        "service_connector_class",
        "voltage_drop_estimate_pu",
        "review_required",
        "review_reason",
        "transformer_type_id",
        "pylovo_source_id",
        "pylovo_source_category",
    ]:
        table.loc[idx, column] = edge.get(column)


def issue(reason: str, element_id: str, element_type: str, detail: str = "") -> dict[str, Any]:
    return {
        "reason": reason,
        "element_id": element_id,
        "element_type": element_type,
        "detail": detail,
        "source_class": "",
        "voltage_layer": "",
    }


def issue_reason(issues: list[dict[str, Any]]) -> str:
    if not issues:
        return ""
    return ";".join(sorted({str(item["reason"]) for item in issues}))


def same_voltage(a: Any, b: Any) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except Exception:
        return False


def transformer_voltage_ok(hv: Any, lv: Any) -> bool:
    try:
        return float(hv) >= 1.0 and float(lv) < 1.0 and float(hv) > float(lv)
    except Exception:
        return False


def positive_float(value: Any) -> float | None:
    try:
        result = float(value)
    except Exception:
        return None
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def nonnegative_float(value: Any) -> float:
    try:
        result = float(value)
    except Exception:
        return 0.0
    if not math.isfinite(result) or result < 0:
        return 0.0
    return result


def safe_filename(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def format_metric(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return ""
        return f"{float(value):.6g}"
    except Exception:
        return str(value)
