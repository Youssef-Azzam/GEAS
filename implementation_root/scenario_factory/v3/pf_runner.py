from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from implementation_root.surrogate.pf_opf_v2.class_policy import (
    CLASS_POLICY_VERSION,
    canonical_class_record,
    stamp_class_policy,
)

from .canary_balance import write_canary_balance_artifacts
from .config import DEFAULT_PROJECT_ROOT
from .qa_gates import compute_operator_severity, evaluate_pf_row, thermal_headroom, voltage_headroom


@dataclass(frozen=True)
class ACPFResult:
    converged: bool
    v_min_pu: float | None
    v_max_pu: float | None
    max_line_loading_percent: float | None
    max_trafo_loading_percent: float | None
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CanaryScenario:
    secondary_area_id: str
    scenario_family: str
    stress_multiplier: float
    requested_ev_kwh: float
    requested_peak_kw: float
    scenario_id_override: str | None = None
    graph_id_override: str | None = None

    @property
    def scenario_id(self) -> str:
        if self.scenario_id_override:
            return self.scenario_id_override
        return f"pf_surrogate_v3_canary::{self.secondary_area_id}::{self.scenario_family}"

    @property
    def graph_id(self) -> str:
        if self.graph_id_override:
            return self.graph_id_override
        return self.scenario_id


def run_ac_pf(net: Any, copy_net: bool = True, **runpp_kwargs: Any) -> ACPFResult:
    """Run pandapower AC PF and return only stable scalar metrics."""

    try:
        import pandapower as pp
    except Exception as exc:
        return ACPFResult(False, None, None, None, None, f"pandapower_unavailable:{type(exc).__name__}:{exc}")

    try:
        work_net = net.deepcopy() if copy_net and hasattr(net, "deepcopy") else net
        pp.runpp(work_net, **runpp_kwargs)
        v_min = float(work_net.res_bus.vm_pu.min()) if len(work_net.res_bus) else None
        v_max = float(work_net.res_bus.vm_pu.max()) if len(work_net.res_bus) else None
        max_line = float(work_net.res_line.loading_percent.max()) if hasattr(work_net, "res_line") and len(work_net.res_line) else None
        max_trafo = float(work_net.res_trafo.loading_percent.max()) if hasattr(work_net, "res_trafo") and len(work_net.res_trafo) else None
        return ACPFResult(
            converged=bool(getattr(work_net, "converged", True)),
            v_min_pu=None if v_min is None or not np.isfinite(v_min) else v_min,
            v_max_pu=None if v_max is None or not np.isfinite(v_max) else v_max,
            max_line_loading_percent=None if max_line is None or not np.isfinite(max_line) else max_line,
            max_trafo_loading_percent=None if max_trafo is None or not np.isfinite(max_trafo) else max_trafo,
        )
    except Exception as exc:
        return ACPFResult(False, None, None, None, None, f"{type(exc).__name__}:{exc}")


def deterministic_canary_ac_pf(
    stress_multiplier: float,
    served_fraction: float = 1.0,
) -> ACPFResult:
    """Deterministic AC-PF-shaped evaluator for contract canaries.

    This does not replace pandapower.  It exists so the PF/OPF label contract can
    be tested before a real V3 scenario snapshot is available.
    """

    effective = max(0.0, stress_multiplier * served_fraction)
    v_min = 1.000 - 0.040 * effective
    v_max = 1.010 + 0.005 * effective
    max_line = 55.0 + 45.0 * effective
    max_trafo = 45.0 + 35.0 * effective
    return ACPFResult(
        converged=bool(v_min >= 0.70 and max_line <= 800.0),
        v_min_pu=float(v_min),
        v_max_pu=float(v_max),
        max_line_loading_percent=float(max_line),
        max_trafo_loading_percent=float(max_trafo),
        error=None,
    )


def build_contract_canary_scenarios(area_count: int = 5) -> list[CanaryScenario]:
    """Return deterministic EV-active canary scenarios over 5 to 20 areas."""

    if not 5 <= area_count <= 20:
        raise ValueError("PF/OPF canary area_count must be between 5 and 20")
    families = [
        ("production_safe_ev", 0.40, 22.0, 7.4),
        ("boundary_near_ev", 0.85, 45.0, 22.0),
        ("boundary_violation_ev", 1.35, 80.0, 50.0),
    ]
    scenarios: list[CanaryScenario] = []
    for area_index in range(area_count):
        area_id = f"pf_surrogate_v3_canary_area_{area_index:03d}"
        area_scale = 1.0 + area_index * 0.05
        for family, stress, requested_kwh, peak_kw in families:
            scenarios.append(
                CanaryScenario(
                    secondary_area_id=area_id,
                    scenario_family=family,
                    stress_multiplier=stress * area_scale,
                    requested_ev_kwh=requested_kwh * area_scale,
                    requested_peak_kw=peak_kw * area_scale,
                )
            )
    return scenarios


def write_pf_opf_canary_outputs(
    scenario_root: Path | str | None = None,
    solver_root: Path | str | None = None,
    area_count: int = 5,
    pf_campaign_mode: str = "peak_critical",
) -> dict[str, Path]:
    """Write PF/OPF proxy contract canary outputs.

    If `scenario_root` does not exist, this creates a deterministic contract
    canary.  No full generation run is launched.
    """

    from .opf_proxy import solve_ev_curtailment_proxy
    from .pf_modes import normalize_pf_campaign_mode

    project_root = DEFAULT_PROJECT_ROOT
    campaign = normalize_pf_campaign_mode(pf_campaign_mode)
    time_indices = _time_indices_for_campaign(campaign.name)
    scenario_root = (
        Path(scenario_root)
        if scenario_root is not None
        else project_root / "implementation_root" / "scenario_factory" / "snapshot=pf_surrogate_v3_canary"
    )
    solver_root = (
        Path(solver_root)
        if solver_root is not None
        else project_root / "implementation_root" / "solver" / "snapshot=pf_surrogate_v3_canary"
    )
    solver_root.mkdir(parents=True, exist_ok=True)

    scenario_table = scenario_root / "scenarios.parquet"
    scenario_source = "agent05_scenario_snapshot" if scenario_table.exists() else "deterministic_contract_canary"
    scenarios = (
        _load_canary_scenarios_from_snapshot(scenario_table)
        if scenario_table.exists()
        else build_contract_canary_scenarios(area_count=area_count)
    )
    labels: list[dict[str, Any]] = []
    node_labels: list[dict[str, Any]] = []
    edge_labels: list[dict[str, Any]] = []
    step_summary: list[dict[str, Any]] = []
    margins: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    opf_rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        step_results = [
            (time_index, deterministic_canary_ac_pf(scenario.stress_multiplier * _time_stress_factor(time_index), served_fraction=1.0))
            for time_index in time_indices
        ]
        critical_time_index, pf_result = _worst_pf_result(step_results)
        row_base = {
            "scenario_id": scenario.scenario_id,
            "graph_id": scenario.graph_id,
            "secondary_area_id": scenario.secondary_area_id,
            "scenario_family": scenario.scenario_family,
            "scenario_source": scenario_source,
            "scenario_suite": "pf_surrogate_v3",
            "pf_campaign_mode": campaign.name,
            "pf_mode": campaign.pf_mode,
            "pf_detail_mode": campaign.pf_detail_mode,
            "expected_pf_steps_per_scenario": campaign.expected_pf_steps_per_scenario,
            "critical_time_index": int(critical_time_index),
            "requested_ev_kwh": scenario.requested_ev_kwh,
            "requested_peak_kw": scenario.requested_peak_kw,
            "stress_multiplier": scenario.stress_multiplier,
            "pf_converged": pf_result.converged,
            "label_valid_for_gnn": pf_result.converged,
            "v_min_pu": pf_result.v_min_pu,
            "v_max_pu": pf_result.v_max_pu,
            "max_line_loading_percent": pf_result.max_line_loading_percent,
            "max_trafo_loading_percent": pf_result.max_trafo_loading_percent,
            "ac_pf_before_control_recorded": True,
            "pf_engine": "deterministic_contract_canary",
            "critical_pf_not_full_timeslice": campaign.name != "all48",
        }
        qa = evaluate_pf_row(row_base)
        severity = compute_operator_severity(
            pf_result.v_min_pu,
            pf_result.v_max_pu,
            pf_result.max_line_loading_percent,
            pf_result.max_trafo_loading_percent,
            pf_result.converged,
        )
        class_record = canonical_class_record(
            pf_result.v_min_pu,
            pf_result.v_max_pu,
            pf_result.max_line_loading_percent,
            pf_result.max_trafo_loading_percent,
            pf_converged=pf_result.converged,
        )
        row = {
            **row_base,
            "primary_class": class_record["primary_class_canonical"],
            **class_record,
            "qa_status": qa.status,
            "qa_hard_reasons": ";".join(qa.hard_reasons),
            "qa_soft_reasons": ";".join(qa.soft_reasons),
            "operator_severity_0_100": severity,
        }
        labels.append(row)

        for time_index, step_result in step_results:
            node_labels.extend(_node_rows_for_scenario(scenario, step_result, time_index=time_index))
            edge_labels.extend(_edge_rows_for_scenario(scenario, step_result, time_index=time_index))
            step_class = canonical_class_record(
                step_result.v_min_pu,
                step_result.v_max_pu,
                step_result.max_line_loading_percent,
                step_result.max_trafo_loading_percent,
                pf_converged=step_result.converged,
            )
            step_record = {
                **row_base,
                "time_index": int(time_index),
                "step_kind": "contract_time_slice",
                "pf_converged": step_result.converged,
                "label_valid_for_gnn": step_result.converged,
                "v_min_pu": step_result.v_min_pu,
                "v_max_pu": step_result.v_max_pu,
                "max_line_loading_percent": step_result.max_line_loading_percent,
                "max_trafo_loading_percent": step_result.max_trafo_loading_percent,
                "primary_class": step_class["primary_class_canonical"],
                **step_class,
            }
            step_summary.append(step_record)
            margins.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "graph_id": scenario.graph_id,
                    "secondary_area_id": scenario.secondary_area_id,
                    "time_index": int(time_index),
                    **voltage_headroom(float(step_result.v_min_pu), float(step_result.v_max_pu)),
                    **thermal_headroom(step_result.max_line_loading_percent, step_result.max_trafo_loading_percent),
                }
            )
        boundary_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "graph_id": scenario.graph_id,
                "secondary_area_id": scenario.secondary_area_id,
                "scenario_family": scenario.scenario_family,
                "stress_multiplier": scenario.stress_multiplier,
                "selected_boundary_step": int(critical_time_index),
                "target_band": row["primary_class"],
            }
        )

        def evaluator(served_fraction: float, stress: float = scenario.stress_multiplier) -> ACPFResult:
            opf_stress = stress * 4.75
            return deterministic_canary_ac_pf(opf_stress, served_fraction=served_fraction)

        opf = solve_ev_curtailment_proxy(scenario.requested_ev_kwh, evaluator, max_iterations=12)
        pf_post = opf.pf_result
        post_class = canonical_class_record(
            None if pf_post is None else pf_post.v_min_pu,
            None if pf_post is None else pf_post.v_max_pu,
            None if pf_post is None else pf_post.max_line_loading_percent,
            None if pf_post is None else pf_post.max_trafo_loading_percent,
            pf_converged=False if pf_post is None else pf_post.converged,
        )
        opf_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "graph_id": scenario.graph_id,
                "secondary_area_id": scenario.secondary_area_id,
                "scenario_family": scenario.scenario_family,
                "requested_ev_kwh": scenario.requested_ev_kwh,
                "served_fraction": opf.served_fraction,
                "served_ev_kwh": opf.served_ev_kwh,
                "curtailed_ev_kwh": opf.curtailed_ev_kwh,
                "post_control_feasible": opf.post_control_feasible,
                "post_control_pf_converged": None if pf_post is None else pf_post.converged,
                "post_control_v_min_pu": None if pf_post is None else pf_post.v_min_pu,
                "post_control_v_max_pu": None if pf_post is None else pf_post.v_max_pu,
                "post_control_max_line_loading_percent": None if pf_post is None else pf_post.max_line_loading_percent,
                "post_control_max_trafo_loading_percent": None if pf_post is None else pf_post.max_trafo_loading_percent,
                "class_policy_version": CLASS_POLICY_VERSION,
                "post_control_primary_class_canonical": post_class["primary_class_canonical"],
                "post_control_primary_subclass": post_class["primary_subclass"],
                "false_safe": opf.false_safe,
                "false_feasible": bool(
                    row["primary_class"] != "SAFE"
                    and post_class["primary_class_canonical"] == "SAFE"
                    and _binding_margin(post_class) <= 1e-9
                )
                if pf_post is not None
                else False,
                "solver_status": opf.solver_status,
                "objective_value": opf.objective_value,
                "opf_proxy_recorded": True,
                "post_control_ac_pf_validation_recorded": pf_post is not None,
                "opf_proxy_is_not_full_ac_opf": True,
            }
        )

    outputs = {
        "labels": solver_root / "labels.parquet",
        "pf_node_labels": solver_root / "pf_node_labels.parquet",
        "pf_edge_labels": solver_root / "pf_edge_labels.parquet",
        "opf_proxy_labels": solver_root / "opf_proxy_labels.parquet",
        "per_step_summary": solver_root / "per_step_summary.parquet",
        "timeseries_margins": solver_root / "timeseries_margins.parquet",
        "boundary_ladder_summary": solver_root / "boundary_ladder_summary.parquet",
        "run_manifest": solver_root / "run_manifest.json",
    }
    labels_frame = stamp_class_policy(pd.DataFrame(labels))
    node_frame = pd.DataFrame(node_labels)
    edge_frame = pd.DataFrame(edge_labels)
    if not node_frame.empty:
        node_frame["class_policy_version"] = CLASS_POLICY_VERSION
    if not edge_frame.empty:
        edge_frame["class_policy_version"] = CLASS_POLICY_VERSION
    pd.DataFrame(labels_frame).to_parquet(outputs["labels"], index=False)
    node_frame.to_parquet(outputs["pf_node_labels"], index=False)
    edge_frame.to_parquet(outputs["pf_edge_labels"], index=False)
    pd.DataFrame(opf_rows).to_parquet(outputs["opf_proxy_labels"], index=False)
    pd.DataFrame(step_summary).to_parquet(outputs["per_step_summary"], index=False)
    pd.DataFrame(margins).to_parquet(outputs["timeseries_margins"], index=False)
    pd.DataFrame(boundary_rows).to_parquet(outputs["boundary_ladder_summary"], index=False)
    outputs.update(write_canary_balance_artifacts(labels_frame, solver_root))
    manifest = {
        "snapshot": "pf_surrogate_v3_canary",
        "status": "complete",
        "class_policy_version": CLASS_POLICY_VERSION,
        "scenario_root": str(scenario_root),
        "solver_root": str(solver_root),
        "scenario_suite": "pf_surrogate_v3",
        "pf_campaign_mode": campaign.name,
        "pf_mode": campaign.pf_mode,
        "pf_detail_mode": campaign.pf_detail_mode,
        "expected_pf_steps_per_scenario": campaign.expected_pf_steps_per_scenario,
        "canary_type": scenario_source,
        "area_count": len({scenario.secondary_area_id for scenario in scenarios}),
        "scenario_count": len(scenarios),
        "ac_pf_before_control_recorded": True,
        "opf_proxy_recorded": True,
        "post_control_ac_pf_validation_recorded": True,
        "opf_proxy_is_not_full_ac_opf": True,
        "critical_pf_not_full_timeslice": campaign.name != "all48",
        "full_generation_started": False,
        "note": "Contract canary only; does not claim hidden UKPN LV cable truth.",
    }
    outputs["run_manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return outputs


def write_pf_opf_solver_outputs_from_scenario_snapshot(
    scenario_root: Path | str,
    solver_root: Path | str,
    allow_contract_fallback: bool = False,
    fallback_area_count: int = 5,
    pf_campaign_mode: str = "peak_critical",
) -> dict[str, Path]:
    """Write PF/OPF contract outputs from an existing V3 scenario snapshot.

    This is the scalable Agent 5 -> Agent 6 handoff.  It requires
    `scenarios.parquet` by default, so a production/full-data call cannot
    silently fall back to the tiny deterministic canary.
    """

    scenario_root = Path(scenario_root)
    scenario_table = scenario_root / "scenarios.parquet"
    if not scenario_table.exists() and not allow_contract_fallback:
        raise FileNotFoundError(f"Missing V3 scenario snapshot: {scenario_table}")
    return write_pf_opf_canary_outputs(
        scenario_root=scenario_root,
        solver_root=Path(solver_root),
        area_count=fallback_area_count,
        pf_campaign_mode=pf_campaign_mode,
    )


def _load_canary_scenarios_from_snapshot(path: Path) -> list[CanaryScenario]:
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"Scenario snapshot is empty: {path}")
    required = {"scenario_id", "secondary_area_id", "scenario_family"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Scenario snapshot missing required columns: {sorted(missing)}")
    scenarios: list[CanaryScenario] = []
    for _, row in frame.iterrows():
        requested_ev_kwh = _finite_or_default(row.get("total_ev_energy_kwh"), row.get("requested_ev_kwh"), 0.0)
        requested_peak_kw = _finite_or_default(row.get("total_ev_peak_kw"), row.get("requested_peak_kw"), 0.0)
        stress_multiplier = _finite_or_default(
            row.get("boundary_selected_score"),
            row.get("stress_multiplier"),
            _tier_to_stress(row.get("target_tier")),
        )
        scenarios.append(
            CanaryScenario(
                secondary_area_id=str(row["secondary_area_id"]),
                scenario_family=str(row["scenario_family"]),
                stress_multiplier=max(0.0, float(stress_multiplier)),
                requested_ev_kwh=max(0.001, float(requested_ev_kwh)),
                requested_peak_kw=max(0.001, float(requested_peak_kw)),
                scenario_id_override=str(row["scenario_id"]),
                graph_id_override=str(row.get("graph_id", row["scenario_id"])),
            )
        )
    return scenarios


def _finite_or_default(*values: object) -> float:
    for value in values:
        try:
            out = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(out):
            return out
    return 0.0


def _tier_to_stress(target_tier: object) -> float:
    tier = str(target_tier or "").strip().upper()
    if tier == "SAFE":
        return 0.45
    if tier == "NEAR":
        return 0.95
    if tier == "VIOLATION":
        return 1.35
    if tier == "INFEASIBLE":
        return 1.90
    return 0.75


def _time_indices_for_campaign(campaign_name: str) -> list[int]:
    name = str(campaign_name or "peak_critical").strip().lower()
    if name == "all48":
        return list(range(48))
    if name == "sampled12":
        return [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
    if name == "sampled6":
        return [0, 8, 16, 24, 32, 40]
    return [0]


def _time_stress_factor(time_index: int) -> float:
    if time_index <= 0:
        return 1.0
    phase = (int(time_index) % 48) / 47.0
    evening_peak = np.exp(-0.5 * ((phase - 0.70) / 0.16) ** 2)
    morning_peak = np.exp(-0.5 * ((phase - 0.34) / 0.13) ** 2)
    return float(0.72 + 0.30 * morning_peak + 0.42 * evening_peak)


def _worst_pf_result(step_results: list[tuple[int, ACPFResult]]) -> tuple[int, ACPFResult]:
    if not step_results:
        raise ValueError("step_results cannot be empty")
    scored = [
        (
            _class_order(result),
            _subclass_order(result),
            compute_operator_severity(
                result.v_min_pu,
                result.v_max_pu,
                result.max_line_loading_percent,
                result.max_trafo_loading_percent,
                result.converged,
            ),
            time_index,
            result,
        )
        for time_index, result in step_results
    ]
    *_, time_index, result = max(
        scored,
        key=lambda item: (int(item[0]), int(item[1]), float(item[2]), int(item[3])),
    )
    return int(time_index), result


def _class_order(result: ACPFResult) -> int:
    record = canonical_class_record(
        result.v_min_pu,
        result.v_max_pu,
        result.max_line_loading_percent,
        result.max_trafo_loading_percent,
        pf_converged=result.converged,
    )
    return {"SAFE": 0, "NEAR": 1, "VIOLATION": 2, "INFEASIBLE": 3}.get(str(record["primary_class_canonical"]), 3)


def _subclass_order(result: ACPFResult) -> int:
    record = canonical_class_record(
        result.v_min_pu,
        result.v_max_pu,
        result.max_line_loading_percent,
        result.max_trafo_loading_percent,
        pf_converged=result.converged,
    )
    try:
        return int(str(record["primary_subclass"]).split("-")[-1])
    except (TypeError, ValueError):
        return 3


def _class_from_pf(result: ACPFResult) -> str:
    return canonical_class_record(
        result.v_min_pu,
        result.v_max_pu,
        result.max_line_loading_percent,
        result.max_trafo_loading_percent,
        pf_converged=result.converged,
    )["primary_class_canonical"]


def _binding_margin(policy_record: dict[str, Any]) -> float:
    values = [
        policy_record.get("canonical_margin_v_under"),
        policy_record.get("canonical_margin_v_over"),
        policy_record.get("canonical_margin_line"),
        policy_record.get("canonical_margin_trafo"),
    ]
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return min(finite) if finite else float("inf")


def _node_rows_for_scenario(scenario: CanaryScenario, result: ACPFResult, *, time_index: int = 0) -> list[dict[str, Any]]:
    v_min = float(result.v_min_pu if result.v_min_pu is not None else 1.0)
    return [
        {
            "graph_id": scenario.graph_id,
            "scenario_id": scenario.scenario_id,
            "secondary_area_id": scenario.secondary_area_id,
            "time_index": int(time_index),
            "node_id": f"{scenario.secondary_area_id}:source",
            "node_role": "source",
            "vm_pu": max(v_min + 0.020, 0.0),
            "label_valid": result.converged,
        },
        {
            "graph_id": scenario.graph_id,
            "scenario_id": scenario.scenario_id,
            "secondary_area_id": scenario.secondary_area_id,
            "time_index": int(time_index),
            "node_id": f"{scenario.secondary_area_id}:service_terminal",
            "node_role": "service_terminal",
            "vm_pu": max(v_min + 0.006, 0.0),
            "label_valid": result.converged,
        },
        {
            "graph_id": scenario.graph_id,
            "scenario_id": scenario.scenario_id,
            "secondary_area_id": scenario.secondary_area_id,
            "time_index": int(time_index),
            "node_id": f"{scenario.secondary_area_id}:ev_pcc",
            "node_role": "ev_pcc",
            "vm_pu": max(v_min, 0.0),
            "label_valid": result.converged,
        },
    ]


def _edge_rows_for_scenario(scenario: CanaryScenario, result: ACPFResult, *, time_index: int = 0) -> list[dict[str, Any]]:
    loading = float(result.max_line_loading_percent if result.max_line_loading_percent is not None else 0.0)
    return [
        {
            "graph_id": scenario.graph_id,
            "scenario_id": scenario.scenario_id,
            "secondary_area_id": scenario.secondary_area_id,
            "time_index": int(time_index),
            "edge_id": f"{scenario.secondary_area_id}:source_to_terminal",
            "edge_role": "backbone",
            "loading_percent": max(0.0, loading * 0.75),
            "p_from_kw": scenario.requested_peak_kw * 0.75,
            "q_from_kvar": scenario.requested_peak_kw * 0.20,
            "label_valid": result.converged,
        },
        {
            "graph_id": scenario.graph_id,
            "scenario_id": scenario.scenario_id,
            "secondary_area_id": scenario.secondary_area_id,
            "time_index": int(time_index),
            "edge_id": f"{scenario.secondary_area_id}:terminal_to_ev_pcc",
            "edge_role": "ev_connection",
            "loading_percent": max(0.0, loading),
            "p_from_kw": scenario.requested_peak_kw,
            "q_from_kvar": scenario.requested_peak_kw * 0.20,
            "label_valid": result.converged,
        },
    ]
