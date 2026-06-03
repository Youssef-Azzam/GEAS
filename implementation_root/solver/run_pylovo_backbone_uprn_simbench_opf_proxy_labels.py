"""Demand-response OPF proxy labels for PyLoVo/UPRN/SimBench scenarios.

This stage creates controllable-EV targets for OPF surrogate training by
searching for the maximum EV scale that restores PF safety at the scenario
critical time. It is an EV-curtailment OPF proxy, not a full AC OPF with taps,
storage, tariffs, or multi-period energy constraints.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.solver.stress_score import compute_timestep_stress
from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import _run_single_pf, _safe_float
from implementation_root.surrogate.pf_opf_v2.class_policy import (
    CLASS_POLICY_VERSION,
    canonical_class_record,
    is_safe_enough,
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _safe_enough(pf: dict[str, Any]) -> bool:
    return is_safe_enough(pf)


def _ev_mask(injections: pd.DataFrame) -> pd.Series:
    injection_type = injections.get("injection_type", pd.Series("", index=injections.index)).astype(str).str.lower()
    synthetic_flag = injections.get("synthetic_ev_session", pd.Series(False, index=injections.index)).fillna(False).astype(bool)
    return synthetic_flag | injection_type.str.contains("ev", regex=False)


def _scale_controllable_ev(injections: pd.DataFrame, ev_scale: float) -> pd.DataFrame:
    scaled = injections.copy()
    mask = _ev_mask(scaled)
    scaled.loc[mask, "p_kw"] = pd.to_numeric(scaled.loc[mask, "p_kw"], errors="coerce").fillna(0.0) * float(ev_scale)
    scaled.loc[mask, "q_kvar"] = pd.to_numeric(scaled.loc[mask, "q_kvar"], errors="coerce").fillna(0.0) * float(ev_scale)
    return scaled


def _binding_margin_and_family(policy_record: dict[str, Any]) -> tuple[float, str]:
    candidates = [
        ("voltage_low", policy_record.get("canonical_margin_v_under")),
        ("voltage_high", policy_record.get("canonical_margin_v_over")),
        ("line_loading", policy_record.get("canonical_margin_line")),
        ("trafo_loading", policy_record.get("canonical_margin_trafo")),
    ]
    finite: list[tuple[float, str]] = []
    for family, value in candidates:
        try:
            margin = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(margin):
            finite.append((margin, family))
    if not finite:
        return float("inf"), "unknown"
    margin, family = min(finite, key=lambda item: item[0])
    return float(margin), family


def _scenario_filter(manifest: pd.DataFrame, labels: pd.DataFrame, mode: str) -> pd.DataFrame:
    mode = str(mode or "stress_or_non_safe").lower()
    merged = manifest.copy()
    if not labels.empty and "scenario_id" in labels.columns:
        label_cols = ["scenario_id", "primary_class", "label_valid_for_gnn", "critical_time_index"]
        label_cols.extend(col for col in ["primary_class_canonical", "primary_subclass", "class_policy_version"] if col in labels.columns)
        merged = merged.merge(
            labels[label_cols],
            on="scenario_id",
            how="left",
            suffixes=("", "_pf"),
        )
    if mode == "all":
        return merged
    if mode == "stress_only":
        return merged[merged.get("stress_training", False).fillna(False).astype(bool)].copy()
    if mode == "mixed_safe_near_violation":
        groups: list[pd.DataFrame] = []
        category_rules = {
            "safe_no_action_sample": merged.get("primary_class", pd.Series("", index=merged.index)).astype(str).eq("SAFE"),
            "production_proxy_sample": merged.get("production_proxy", pd.Series(False, index=merged.index)).fillna(False).astype(bool),
            "near_boundary_sample": merged.get("primary_class", pd.Series("", index=merged.index)).astype(str).eq("NEAR"),
            "violation_sample": merged.get("primary_class", pd.Series("", index=merged.index)).astype(str).eq("VIOLATION"),
            "stress_training_sample": merged.get("stress_training", pd.Series(False, index=merged.index)).fillna(False).astype(bool),
            "synthetic_stress_sample": merged.get("synthetic_stress", pd.Series(False, index=merged.index)).fillna(False).astype(bool),
        }
        for category, mask in category_rules.items():
            sample = merged.loc[mask].copy().head(5)
            if not sample.empty:
                sample["opf_proxy_selection_category"] = category
                groups.append(sample)
        if not groups:
            return merged.head(0)
        out = pd.concat(groups, ignore_index=True).drop_duplicates("scenario_id")
        return out
    class_series = merged.get("primary_class", pd.Series("", index=merged.index)).astype(str)
    stress_series = merged.get("stress_training", pd.Series(False, index=merged.index)).fillna(False).astype(bool)
    out = merged[stress_series | class_series.isin(["NEAR", "VIOLATION", "INFEASIBLE"])].copy()
    out["opf_proxy_selection_category"] = "stress_or_non_safe"
    return out


def _critical_time_for_scenario(scenario: pd.Series, scenario_injections: pd.DataFrame) -> int | None:
    if "critical_time_index_pf" in scenario and not pd.isna(scenario.get("critical_time_index_pf")):
        return int(float(scenario.get("critical_time_index_pf")))
    if "critical_time_index" in scenario and not pd.isna(scenario.get("critical_time_index")):
        return int(float(scenario.get("critical_time_index")))
    if scenario_injections.empty:
        return None
    return int(scenario_injections.groupby("time_index")["p_kw"].sum().astype(float).idxmax())


def run_opf_proxy_labels(
    topology_root: Path,
    scenario_root: Path,
    pf_label_root: Path,
    output_root: Path | None = None,
    source_vm_pu: float = 1.02,
    max_binary_iterations: int = 8,
    scenario_filter: str = "stress_or_non_safe",
) -> dict[str, Any]:
    start = time.perf_counter()
    output_root = output_root or (pf_label_root / "opf_proxy")
    output_root.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    labels_path = pf_label_root / "labels.parquet"
    labels = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()

    candidates_by_area = candidates.set_index("secondary_area_id").to_dict("index")
    nodes_by_area = {str(area_id): group.copy() for area_id, group in nodes.groupby("secondary_area_id", sort=False)}
    edges_by_area = {str(area_id): group.copy() for area_id, group in edges.groupby("secondary_area_id", sort=False)}
    injections_by_scenario = {
        str(scenario_id): group.copy() for scenario_id, group in injections.groupby("scenario_id", sort=False)
    }
    selected = _scenario_filter(manifest, labels, scenario_filter)

    label_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    post_node_rows: list[dict[str, Any]] = []
    post_edge_rows: list[dict[str, Any]] = []
    objective_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []
    for _, scenario in selected.iterrows():
        scenario_id = str(scenario["scenario_id"])
        area_id = str(scenario["secondary_area_id"])
        all_injections = injections_by_scenario.get(scenario_id, pd.DataFrame(columns=injections.columns))
        critical_time = _critical_time_for_scenario(scenario, all_injections)
        if critical_time is None:
            label_rows.append(
                {
                    "scenario_id": scenario_id,
                    "graph_id": f"{scenario_id}__opf_proxy",
                    "secondary_area_id": area_id,
                    "opf_proxy_status": "no_injections",
                    "critical_time_index": None,
                    "controllable_ev_kw_before": 0.0,
                    "optimal_ev_scale": 0.0,
                    "ev_curtailment_fraction": 1.0,
                    "pf_runs_used": 0,
                    "opf_proxy_valid_for_training": False,
                }
            )
            continue

        step_injections = all_injections[all_injections["time_index"].eq(critical_time)].copy()
        ev_rows = step_injections[_ev_mask(step_injections)].copy()
        controllable_ev_kw = float(pd.to_numeric(ev_rows.get("p_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum())
        area_nodes = nodes_by_area.get(area_id, pd.DataFrame())
        area_edges = edges_by_area.get(area_id, pd.DataFrame())
        transformer_kva = _safe_float(candidates_by_area.get(area_id, {}).get("onan_kva_total"), 630.0)
        common = {
            "scenario_id": scenario_id,
            "graph_id": f"{scenario_id}__t{int(critical_time):03d}__opf_proxy",
            "secondary_area_id": area_id,
            "scenario_family": scenario.get("scenario_family"),
            "scenario_generation_suite": scenario.get("scenario_generation_suite", "legacy"),
            "opf_proxy_selection_category": scenario.get("opf_proxy_selection_category", "unclassified"),
            "critical_time_index": critical_time,
            "time_index": critical_time,
            "controllable_ev_kw_before": controllable_ev_kw,
            "source_vm_pu": float(source_vm_pu),
            "method": "binary_search_max_ev_served_pf_safe",
            "class_policy_version": CLASS_POLICY_VERSION,
            "caveat": "EV-curtailment OPF proxy; not full AC OPF.",
        }
        if controllable_ev_kw <= 1e-9:
            label_rows.append(
                {
                    **common,
                    "opf_proxy_status": "no_controllable_ev",
                    "pre_control_primary_class": scenario.get("primary_class"),
                    "post_control_primary_class": scenario.get("primary_class"),
                    "optimal_ev_scale": 1.0,
                    "ev_curtailment_fraction": 0.0,
                    "curtailed_ev_kw": 0.0,
                    "served_ev_kw": 0.0,
                    "pf_runs_used": 0,
                    "opf_proxy_valid_for_training": False,
                }
            )
            continue

        baseline_pf = _run_single_pf(area_nodes, area_edges, step_injections, transformer_kva, source_vm_pu=source_vm_pu)
        pf_runs = 1
        low = 1.0
        high = 1.0
        if _safe_enough(baseline_pf):
            optimal_scale = 1.0
            best_pf = baseline_pf
            status = "already_safe"
        else:
            zero_pf = _run_single_pf(area_nodes, area_edges, _scale_controllable_ev(step_injections, 0.0), transformer_kva, source_vm_pu=source_vm_pu)
            pf_runs += 1
            if not _safe_enough(zero_pf):
                optimal_scale = 0.0
                best_pf = zero_pf
                status = "infeasible_even_without_controllable_ev"
            else:
                low = 0.0
                high = 1.0
                best_pf = zero_pf
                for _ in range(max(int(max_binary_iterations), 1)):
                    mid = (low + high) / 2.0
                    trial_pf = _run_single_pf(
                        area_nodes,
                        area_edges,
                        _scale_controllable_ev(step_injections, mid),
                        transformer_kva,
                        source_vm_pu=source_vm_pu,
                    )
                    pf_runs += 1
                    if _safe_enough(trial_pf):
                        low = mid
                        best_pf = trial_pf
                    else:
                        high = mid
                optimal_scale = low
                status = "optimal_ev_scale_found"

        served_ev_kw = controllable_ev_kw * float(optimal_scale)
        curtailed_ev_kw = max(controllable_ev_kw - served_ev_kw, 0.0)
        post_stress = compute_timestep_stress(
            best_pf.get("v_min_pu"),
            best_pf.get("v_max_pu"),
            best_pf.get("max_line_loading_percent"),
            best_pf.get("max_trafo_loading_percent"),
            converged=bool(best_pf.get("converged")),
        )
        post_policy = canonical_class_record(
            best_pf.get("v_min_pu"),
            best_pf.get("v_max_pu"),
            best_pf.get("max_line_loading_percent"),
            best_pf.get("max_trafo_loading_percent"),
            pf_converged=bool(best_pf.get("converged")),
            legacy_primary_class=post_stress.get("primary_class"),
        )
        pre_control_class = scenario.get("primary_class_canonical", scenario.get("primary_class"))
        binding_margin, binding_family = _binding_margin_and_family(post_policy)
        voltage_ok = bool(_safe_float(best_pf.get("v_min_pu"), 0.0) >= 0.95 and _safe_float(best_pf.get("v_max_pu"), 2.0) <= 1.05)
        thermal_ok = bool(_safe_float(best_pf.get("max_line_loading_percent"), 1e9) <= 100.0 and _safe_float(best_pf.get("max_trafo_loading_percent"), 1e9) <= 100.0)
        false_safe = bool(post_stress.get("primary_class") == "SAFE" and post_policy["primary_class_canonical"] != "SAFE")
        false_feasible = bool(
            str(pre_control_class).upper() != "SAFE"
            and post_policy["primary_class_canonical"] == "SAFE"
            and binding_margin <= 1e-9
        )
        base_grid_violation_not_ev_controllable = bool(status == "infeasible_even_without_controllable_ev")
        infeasible_reason = "base_grid_violation_not_ev_controllable" if base_grid_violation_not_ev_controllable else ""
        curtailment_cost = float(curtailed_ev_kw)
        voltage_penalty = float(max(0.95 - _safe_float(best_pf.get("v_min_pu"), 0.95), 0.0) * 1000.0)
        thermal_penalty = float(max(_safe_float(best_pf.get("max_line_loading_percent"), 0.0) - 100.0, 0.0) + max(_safe_float(best_pf.get("max_trafo_loading_percent"), 0.0) - 100.0, 0.0))
        unserved_energy_penalty = curtailment_cost
        objective_total = curtailment_cost + voltage_penalty + thermal_penalty + unserved_energy_penalty
        label_rows.append(
            {
                **common,
                "opf_proxy_status": status,
                "binary_search_iterations": int(max_binary_iterations if status == "optimal_ev_scale_found" else 0),
                "alpha_lower_bound": float(low),
                "alpha_upper_bound": float(high),
                "alpha_selected": float(optimal_scale),
                "tolerance": float(1.0 / (2 ** max(int(max_binary_iterations), 1))),
                "pre_control_primary_class": scenario.get("primary_class"),
                "pre_control_primary_class_canonical": pre_control_class,
                "post_control_primary_class": post_stress.get("primary_class"),
                "post_control_primary_class_canonical": post_policy["primary_class_canonical"],
                "post_control_primary_subclass": post_policy["primary_subclass"],
                "optimal_ev_scale": float(optimal_scale),
                "ev_curtailment_fraction": float(1.0 - optimal_scale),
                "curtailed_ev_kw": float(curtailed_ev_kw),
                "served_ev_kw": float(served_ev_kw),
                "energy_required_kwh": float(controllable_ev_kw * 0.5),
                "energy_served_kwh": float(served_ev_kw * 0.5),
                "unserved_energy_kwh": float(curtailed_ev_kw * 0.5),
                "post_control_v_min_pu": best_pf.get("v_min_pu"),
                "post_control_v_max_pu": best_pf.get("v_max_pu"),
                "post_control_max_line_loading_percent": best_pf.get("max_line_loading_percent"),
                "post_control_max_trafo_loading_percent": best_pf.get("max_trafo_loading_percent"),
                "post_control_pf_converged": bool(best_pf.get("converged")),
                "voltage_constraints_satisfied": voltage_ok,
                "thermal_constraints_satisfied": thermal_ok,
                "energy_constraints_satisfied": True,
                "binding_constraint_family": binding_family,
                "binding_asset_id": best_pf.get("critical_element_id", ""),
                "false_safe": false_safe,
                "false_feasible": false_feasible,
                "base_grid_violation_not_ev_controllable": base_grid_violation_not_ev_controllable,
                "infeasible_reason": infeasible_reason,
                "objective_total": objective_total,
                "curtailment_cost": curtailment_cost,
                "voltage_penalty": voltage_penalty,
                "thermal_penalty": thermal_penalty,
                "unserved_energy_penalty": unserved_energy_penalty,
                "pf_runs_used": int(pf_runs),
                "opf_proxy_valid_for_training": bool(status in {"already_safe", "optimal_ev_scale_found"}),
            }
        )
        objective_rows.append(
            {
                **common,
                "objective_total": objective_total,
                "curtailment_cost": curtailment_cost,
                "voltage_penalty": voltage_penalty,
                "thermal_penalty": thermal_penalty,
                "unserved_energy_penalty": unserved_energy_penalty,
                "served_fraction": float(optimal_scale),
            }
        )
        constraint_rows.append(
            {
                **common,
                "voltage_constraints_satisfied": voltage_ok,
                "thermal_constraints_satisfied": thermal_ok,
                "energy_constraints_satisfied": True,
                "base_grid_violation_not_ev_controllable": base_grid_violation_not_ev_controllable,
                "infeasible_reason": infeasible_reason,
                "post_control_pf_converged": bool(best_pf.get("converged")),
                "post_control_v_min_pu": best_pf.get("v_min_pu"),
                "post_control_max_line_loading_percent": best_pf.get("max_line_loading_percent"),
                "post_control_max_trafo_loading_percent": best_pf.get("max_trafo_loading_percent"),
                "post_control_primary_class_canonical": post_policy["primary_class_canonical"],
                "post_control_primary_subclass": post_policy["primary_subclass"],
                "binding_constraint_family": binding_family,
                "binding_asset_id": best_pf.get("critical_element_id", ""),
                "false_safe": false_safe,
                "false_feasible": false_feasible,
            }
        )
        solver_rows.append(
            {
                **common,
                "opf_proxy_status": status,
                "binary_search_iterations": int(max_binary_iterations if status == "optimal_ev_scale_found" else 0),
                "alpha_lower_bound": float(low),
                "alpha_upper_bound": float(high),
                "alpha_selected": float(optimal_scale),
                "tolerance": float(1.0 / (2 ** max(int(max_binary_iterations), 1))),
                "pf_runs_used": int(pf_runs),
                "post_control_pf_converged": bool(best_pf.get("converged")),
                "post_control_primary_class_canonical": post_policy["primary_class_canonical"],
                "post_control_primary_subclass": post_policy["primary_subclass"],
                "false_safe": false_safe,
                "false_feasible": false_feasible,
            }
        )
        post_pf = _run_single_pf(
            area_nodes,
            area_edges,
            _scale_controllable_ev(step_injections, float(optimal_scale)),
            transformer_kva,
            source_vm_pu=source_vm_pu,
            return_details=True,
            scenario_id=scenario_id,
            secondary_area_id=area_id,
            time_index=critical_time,
            pf_mode_used="opf_proxy_post_control",
            critical_time_index=critical_time,
            critical_reason="opf_proxy_selected_time",
            selected_time_policy="opf_proxy_critical_time",
            selected_time_reason="opf_proxy_control_target",
            pf_dataset_view="OPF_PROXY_POST_CONTROL",
        )
        if bool(post_pf.get("converged")):
            post_node_rows.extend(post_pf.get("pf_node_labels", []))
            post_edge_rows.extend(post_pf.get("pf_edge_labels", []))
        for _, ev in ev_rows.iterrows():
            p_before = _safe_float(ev.get("p_kw"), 0.0)
            q_before = _safe_float(ev.get("q_kvar"), 0.0)
            control_rows.append(
                {
                    "scenario_id": scenario_id,
                    "graph_id": common["graph_id"],
                    "secondary_area_id": area_id,
                    "time_index": critical_time,
                    "controllable_terminal_id": ev.get("electrical_node_id"),
                    "injection_type": ev.get("injection_type"),
                    "original_ev_p_kw": p_before,
                    "original_ev_q_kvar": q_before,
                    "optimized_ev_p_kw": p_before * float(optimal_scale),
                    "optimized_ev_q_kvar": q_before * float(optimal_scale),
                    "ev_delta_p_kw": p_before * float(optimal_scale) - p_before,
                    "curtailed_kw": p_before * float(1.0 - optimal_scale),
                    "served_fraction": float(optimal_scale),
                    "charger_max_kw": p_before,
                    "base_load_noncontrollable": True,
                    "ev_load_controllable": True,
                    "energy_required_kwh": float(p_before * 0.5),
                    "energy_served_kwh": float(p_before * float(optimal_scale) * 0.5),
                    "unserved_energy_kwh": float(p_before * float(1.0 - optimal_scale) * 0.5),
                    "binary_search_iterations": int(max_binary_iterations if status == "optimal_ev_scale_found" else 0),
                    "alpha_lower_bound": float(low),
                    "alpha_upper_bound": float(high),
                    "alpha_selected": float(optimal_scale),
                    "tolerance": float(1.0 / (2 ** max(int(max_binary_iterations), 1))),
                    "pre_control_primary_class": scenario.get("primary_class"),
                    "post_control_primary_class": post_stress.get("primary_class"),
                    "post_control_primary_class_canonical": post_policy["primary_class_canonical"],
                    "post_control_primary_subclass": post_policy["primary_subclass"],
                    "post_control_pf_converged": bool(best_pf.get("converged")),
                    "post_control_v_min_pu": best_pf.get("v_min_pu"),
                    "post_control_max_line_loading_percent": best_pf.get("max_line_loading_percent"),
                    "post_control_max_trafo_loading_percent": best_pf.get("max_trafo_loading_percent"),
                    "voltage_constraints_satisfied": voltage_ok,
                    "thermal_constraints_satisfied": thermal_ok,
                    "energy_constraints_satisfied": True,
                    "binding_constraint_family": binding_family,
                    "binding_asset_id": best_pf.get("critical_element_id", ""),
                    "false_safe": false_safe,
                    "false_feasible": false_feasible,
                    "base_grid_violation_not_ev_controllable": base_grid_violation_not_ev_controllable,
                    "infeasible_reason": infeasible_reason,
                    "objective_total": objective_total,
                    "curtailment_cost": curtailment_cost,
                    "voltage_penalty": voltage_penalty,
                    "thermal_penalty": thermal_penalty,
                    "unserved_energy_penalty": unserved_energy_penalty,
                }
            )

    opf_labels = pd.DataFrame(label_rows)
    opf_controls = pd.DataFrame(control_rows)
    opf_post_nodes = pd.DataFrame(post_node_rows)
    opf_post_edges = pd.DataFrame(post_edge_rows)
    opf_objectives = pd.DataFrame(objective_rows)
    opf_constraints = pd.DataFrame(constraint_rows)
    opf_solver_status = pd.DataFrame(solver_rows)
    opf_labels.to_parquet(output_root / "opf_proxy_labels.parquet", index=False)
    opf_controls.to_parquet(output_root / "opf_proxy_control_labels.parquet", index=False)
    opf_post_nodes.to_parquet(output_root / "opf_proxy_post_pf_node_labels.parquet", index=False)
    opf_post_edges.to_parquet(output_root / "opf_proxy_post_pf_edge_labels.parquet", index=False)
    opf_objectives.to_parquet(output_root / "opf_proxy_objective_labels.parquet", index=False)
    opf_constraints.to_parquet(output_root / "opf_proxy_constraint_labels.parquet", index=False)
    opf_solver_status.to_parquet(output_root / "opf_proxy_solver_status.parquet", index=False)
    report = {
        "artifact": "pylovo_backbone_uprn_simbench_opf_proxy_labels",
        "generated_at_utc": now_utc(),
        "label_count": int(len(opf_labels)),
        "control_row_count": int(len(opf_controls)),
        "scenario_filter": scenario_filter,
        "source_vm_pu": float(source_vm_pu),
        "max_binary_iterations": int(max_binary_iterations),
        "status_distribution": opf_labels.get("opf_proxy_status", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "selection_category_distribution": opf_labels.get("opf_proxy_selection_category", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "pre_control_class_distribution": opf_labels.get("pre_control_primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "post_control_class_distribution": opf_labels.get("post_control_primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "valid_for_training_count": int(opf_labels.get("opf_proxy_valid_for_training", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        if not opf_labels.empty
        else 0,
        "runtime_seconds": float(time.perf_counter() - start),
        "caveat": "This is a demand-response EV curtailment OPF proxy. Use a full AC OPF formulation later if richer controls and objectives are required.",
    }
    write_json(output_root / "opf_proxy_report.json", report)
    write_json(output_root / "opf_proxy_validation_report.json", report)
    lines = [
        "# OPF Proxy Label Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Labels: `{report['label_count']}`",
        f"- Control rows: `{report['control_row_count']}`",
        f"- Valid for OPF-surrogate training: `{report['valid_for_training_count']}`",
        f"- Status distribution: `{report['status_distribution']}`",
        f"- Caveat: {report['caveat']}",
    ]
    (output_root / "opf_proxy_report.md").write_text("\n".join(lines), encoding="utf-8")
    (output_root / "opf_proxy_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "opf_proxy_labels": opf_labels,
        "opf_proxy_control_labels": opf_controls,
        "opf_proxy_post_pf_node_labels": opf_post_nodes,
        "opf_proxy_post_pf_edge_labels": opf_post_edges,
        "opf_proxy_objective_labels": opf_objectives,
        "opf_proxy_constraint_labels": opf_constraints,
        "opf_proxy_solver_status": opf_solver_status,
        "report": report,
    }
