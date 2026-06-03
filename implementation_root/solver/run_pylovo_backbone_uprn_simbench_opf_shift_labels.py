"""Final EV schedule-shift OPF labels for all48 PF-ready roots.

This generator consumes existing scenario/topology/PF roots and writes the
``opf_shift`` contract. It does not generate new scenarios. It creates
terminal-level labels that move controllable EV energy between timesteps and
validates the resulting schedule with AC power flow.
"""

from __future__ import annotations

import argparse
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

from implementation_root.solver.opf_shift_contract import (  # noqa: E402
    OPF_SHIFT_CONTRACT_VERSION,
    OPF_SHIFT_DIR,
    validate_opf_shift_contract,
)
from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import (  # noqa: E402
    _run_single_pf,
    _safe_float,
)
from implementation_root.surrogate.pf_opf_v2.class_policy import (  # noqa: E402
    CLASS_POLICY_VERSION,
    canonical_class_record,
)


SCHEDULE_COLUMNS = [
    "scenario_id",
    "graph_id",
    "secondary_area_id",
    "scenario_family",
    "opf_shift_contract_version",
    "class_policy_version",
    "opf_shift_status",
    "selection_category",
    "expected_steps",
    "time_step_hours",
    "source_vm_pu",
    "pre_control_primary_class",
    "pre_control_primary_class_canonical",
    "pre_control_primary_subclass",
    "post_shift_primary_class_canonical",
    "post_shift_primary_subclass",
    "post_shift_feasible",
    "voltage_constraints_satisfied",
    "thermal_constraints_satisfied",
    "energy_constraints_satisfied",
    "all_validation_pf_converged",
    "total_original_ev_kwh",
    "total_shifted_ev_kwh",
    "total_curtailed_ev_kwh",
    "total_served_ev_kwh",
    "total_unserved_ev_kwh",
    "energy_conservation_error_kwh",
    "shifted_terminal_count",
    "changed_time_count",
    "validation_time_count",
    "pf_runs_used",
    "candidate_evaluations",
    "objective_total",
    "binding_constraint_family",
    "binding_asset_id",
    "opf_shift_valid_for_training",
    "regression_eligible",
    "classification_eligible",
    "caveat",
]

TERMINAL_COLUMNS = [
    "scenario_id",
    "graph_id",
    "secondary_area_id",
    "controllable_terminal_id",
    "injection_type",
    "original_time_index",
    "candidate_time_index",
    "original_ev_p_kw",
    "original_ev_q_kvar",
    "optimized_origin_ev_p_kw",
    "optimized_origin_ev_q_kvar",
    "optimized_candidate_ev_p_kw",
    "optimized_candidate_ev_q_kvar",
    "shifted_p_kw",
    "shifted_q_kvar",
    "shift_delta_steps",
    "time_step_hours",
    "energy_shifted_kwh",
    "served_energy_kwh",
    "unserved_energy_kwh",
    "charger_max_kw",
    "target_existing_ev_kw",
    "target_headroom_kw",
    "user_window_satisfied",
    "charger_power_satisfied",
    "energy_conservation_satisfied",
    "post_origin_primary_class_canonical",
    "post_candidate_primary_class_canonical",
    "terminal_shift_rank",
    "status",
]

OBJECTIVE_COLUMNS = [
    "scenario_id",
    "graph_id",
    "secondary_area_id",
    "objective_total",
    "voltage_penalty",
    "thermal_penalty",
    "unserved_energy_penalty",
    "shift_distance_penalty",
    "stress_penalty",
    "shifted_energy_kwh",
    "served_energy_kwh",
    "unserved_energy_kwh",
]

CONSTRAINT_COLUMNS = [
    "scenario_id",
    "graph_id",
    "secondary_area_id",
    "time_index",
    "post_control_pf_converged",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
    "post_control_primary_class_canonical",
    "post_control_primary_subclass",
    "voltage_constraints_satisfied",
    "thermal_constraints_satisfied",
    "binding_constraint_family",
    "binding_asset_id",
    "objective_component",
]

SOLVER_COLUMNS = [
    "scenario_id",
    "graph_id",
    "secondary_area_id",
    "opf_shift_contract_version",
    "opf_shift_status",
    "method",
    "expected_steps",
    "origin_times_considered",
    "candidate_times_considered",
    "shift_actions_accepted",
    "pf_runs_used",
    "candidate_evaluations",
    "max_origin_times",
    "max_candidate_times",
    "max_candidate_evaluations",
    "max_shift_steps",
    "target_stack_multiplier",
    "validate_all_steps",
    "post_shift_feasible",
    "opf_shift_valid_for_training",
    "runtime_seconds",
    "caveat",
]


CLASS_RANK = {"SAFE": 0, "NEAR": 1, "VIOLATION": 2, "INFEASIBLE": 3}
REQUIRED_TOPOLOGY_FILES = ("electrical_nodes.parquet", "electrical_edges.parquet", "topology_candidates.parquet")
REQUIRED_SCENARIO_FILES = ("scenario_manifest.parquet", "injection_timeseries.parquet")
REQUIRED_PF_LABEL_FILES = ("labels.parquet", "per_step_summary.parquet")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _series(frame: pd.DataFrame, column: str, default: Any = None) -> pd.Series:
    if column in frame.columns:
        return frame[column]
    return pd.Series(default, index=frame.index)


def _bool_series(frame: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    return _series(frame, column, default).fillna(default).astype(bool)


def _ev_mask(injections: pd.DataFrame) -> pd.Series:
    if injections.empty:
        return pd.Series(dtype=bool)
    injection_type = _series(injections, "injection_type", "").astype(str).str.lower()
    synthetic_flag = _bool_series(injections, "synthetic_ev_session", False)
    controllable = _bool_series(injections, "controllable", False)
    return controllable | synthetic_flag | injection_type.str.contains("ev", regex=False)


def _controllable_ev_mask(injections: pd.DataFrame) -> pd.Series:
    if injections.empty:
        return pd.Series(dtype=bool)
    p_kw = pd.to_numeric(_series(injections, "p_kw", 0.0), errors="coerce").fillna(0.0)
    return _ev_mask(injections) & _bool_series(injections, "controllable", True) & (p_kw > 1e-9)


def _scenario_filter(manifest: pd.DataFrame, labels: pd.DataFrame, mode: str) -> pd.DataFrame:
    mode = str(mode or "stress_or_non_safe").lower()
    merged = manifest.copy()
    if not labels.empty and "scenario_id" in labels.columns:
        label_cols = [
            "scenario_id",
            "primary_class",
            "primary_class_canonical",
            "primary_subclass",
            "critical_time_index",
            "stress_score",
        ]
        label_cols = [column for column in label_cols if column in labels.columns]
        merged = merged.merge(labels[label_cols], on="scenario_id", how="left", suffixes=("", "_pf"))
    class_series = _series(merged, "primary_class_canonical", _series(merged, "primary_class", "")).astype(str).str.upper()
    stress_series = _bool_series(merged, "stress_training", False)
    opf_eligible = _bool_series(merged, "eligible_for_opf_proxy", True)
    if mode == "all":
        selected = merged.copy()
    elif mode == "near_violation":
        selected = merged[class_series.isin(["NEAR", "VIOLATION"])].copy()
    elif mode == "violation":
        selected = merged[class_series.eq("VIOLATION")].copy()
    elif mode == "safe_high_ev":
        selected = merged[class_series.eq("SAFE")].copy()
    else:
        selected = merged[opf_eligible & (stress_series | class_series.isin(["NEAR", "VIOLATION", "INFEASIBLE"]))].copy()
    selected["opf_shift_selection_category"] = mode
    return selected.reset_index(drop=True)


def _is_complete_sequence(scenario_injections: pd.DataFrame, expected_steps: int) -> bool:
    times = set(pd.to_numeric(_series(scenario_injections, "time_index"), errors="coerce").dropna().astype(int).tolist())
    return times == set(range(int(expected_steps)))


def _policy_from_pf(pf: dict[str, Any]) -> dict[str, Any]:
    return canonical_class_record(
        pf.get("v_min_pu"),
        pf.get("v_max_pu"),
        pf.get("max_line_loading_percent"),
        pf.get("max_trafo_loading_percent"),
        pf_converged=pf.get("converged", pf.get("pf_converged", True)),
    )


def _pf_with_policy(
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    injections: pd.DataFrame,
    transformer_kva: float,
    *,
    source_vm_pu: float,
    scenario_id: str,
    secondary_area_id: str,
    time_index: int,
    return_details: bool = False,
) -> dict[str, Any]:
    pf = _run_single_pf(
        area_nodes,
        area_edges,
        injections,
        transformer_kva,
        source_vm_pu=source_vm_pu,
        return_details=return_details,
        scenario_id=scenario_id,
        secondary_area_id=secondary_area_id,
        time_index=time_index,
        pf_mode_used="opf_shift_post_control",
        critical_time_index=time_index,
        critical_reason="opf_shift_validation_time",
        selected_time_policy="opf_shift_changed_or_stress_time",
        selected_time_reason="final_opf_shift_label_validation",
        pf_dataset_view="OPF_SHIFT_POST_CONTROL",
    )
    policy = _policy_from_pf(pf)
    pf.update(
        {
            "time_index": int(time_index),
            "primary_class_canonical": policy["primary_class_canonical"],
            "primary_subclass": policy["primary_subclass"],
            "canonical_stress_score": policy["canonical_stress_score"],
            "canonical_margin_v_under": policy["canonical_margin_v_under"],
            "canonical_margin_v_over": policy["canonical_margin_v_over"],
            "canonical_margin_line": policy["canonical_margin_line"],
            "canonical_margin_trafo": policy["canonical_margin_trafo"],
        }
    )
    return pf


def _pf_from_step(row: pd.Series | dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {
            "converged": False,
            "primary_class_canonical": "INFEASIBLE",
            "primary_subclass": "INFEASIBLE",
            "canonical_stress_score": 50.0,
        }
    data = dict(row)
    pf = {
        "converged": bool(data.get("pf_converged", data.get("converged", True))),
        "v_min_pu": data.get("v_min_pu"),
        "v_max_pu": data.get("v_max_pu"),
        "max_line_loading_percent": data.get("max_line_loading_percent"),
        "max_trafo_loading_percent": data.get("max_trafo_loading_percent"),
        "critical_element_id": data.get("critical_element_id"),
        "critical_element_type": data.get("critical_element_type"),
        "total_p_kw": data.get("total_p_kw"),
    }
    policy = canonical_class_record(
        pf.get("v_min_pu"),
        pf.get("v_max_pu"),
        pf.get("max_line_loading_percent"),
        pf.get("max_trafo_loading_percent"),
        pf_converged=pf.get("converged", True),
        legacy_primary_class=data.get("primary_class"),
    )
    pf.update(
        {
            "primary_class_canonical": policy["primary_class_canonical"],
            "primary_subclass": policy["primary_subclass"],
            "canonical_stress_score": policy["canonical_stress_score"],
            "canonical_margin_v_under": policy["canonical_margin_v_under"],
            "canonical_margin_v_over": policy["canonical_margin_v_over"],
            "canonical_margin_line": policy["canonical_margin_line"],
            "canonical_margin_trafo": policy["canonical_margin_trafo"],
        }
    )
    return pf


def _class_rank(pf: dict[str, Any]) -> int:
    return CLASS_RANK.get(str(pf.get("primary_class_canonical", "INFEASIBLE")).upper(), 3)


def _objective_components(pf: dict[str, Any], *, shift_distance_steps: int = 0, unserved_kwh: float = 0.0) -> dict[str, float]:
    primary = str(pf.get("primary_class_canonical", "INFEASIBLE")).upper()
    class_penalty = {"SAFE": 0.0, "NEAR": 50.0, "VIOLATION": 500.0, "INFEASIBLE": 5000.0}.get(primary, 5000.0)
    v_min = _safe_float(pf.get("v_min_pu"), float("nan"))
    v_max = _safe_float(pf.get("v_max_pu"), float("nan"))
    line = _safe_float(pf.get("max_line_loading_percent"), float("nan"))
    trafo = _safe_float(pf.get("max_trafo_loading_percent"), float("nan"))
    voltage_penalty = 0.0
    if math.isfinite(v_min):
        voltage_penalty += max(0.95 - v_min, 0.0) * 1000.0
        voltage_penalty += max(0.97 - v_min, 0.0) * 25.0
    else:
        voltage_penalty += 1000.0
    if math.isfinite(v_max):
        voltage_penalty += max(v_max - 1.05, 0.0) * 1000.0
        voltage_penalty += max(v_max - 1.03, 0.0) * 25.0
    thermal_penalty = 0.0
    if math.isfinite(line):
        thermal_penalty += max(line - 100.0, 0.0) * 10.0 + max(line - 90.0, 0.0) * 0.5
    if math.isfinite(trafo):
        thermal_penalty += max(trafo - 100.0, 0.0) * 10.0 + max(trafo - 90.0, 0.0) * 0.5
    stress_penalty = _safe_float(pf.get("canonical_stress_score"), 0.0)
    unserved_energy_penalty = float(unserved_kwh) * 1000.0
    shift_distance_penalty = abs(int(shift_distance_steps)) * 0.01
    total = class_penalty + voltage_penalty + thermal_penalty + stress_penalty + unserved_energy_penalty + shift_distance_penalty
    return {
        "objective_total": float(total),
        "voltage_penalty": float(voltage_penalty),
        "thermal_penalty": float(thermal_penalty),
        "unserved_energy_penalty": float(unserved_energy_penalty),
        "shift_distance_penalty": float(shift_distance_penalty),
        "stress_penalty": float(stress_penalty),
    }


def _objective(pf: dict[str, Any], *, shift_distance_steps: int = 0, unserved_kwh: float = 0.0) -> float:
    return _objective_components(pf, shift_distance_steps=shift_distance_steps, unserved_kwh=unserved_kwh)["objective_total"]


def _worst_pf(pfs: list[dict[str, Any]]) -> dict[str, Any]:
    if not pfs:
        return _pf_from_step(None)
    return sorted(pfs, key=lambda pf: (_class_rank(pf), _safe_float(pf.get("canonical_stress_score"), 0.0)), reverse=True)[0]


def _binding_family(pf: dict[str, Any]) -> tuple[str, str]:
    margins = [
        ("voltage_low", pf.get("canonical_margin_v_under")),
        ("voltage_high", pf.get("canonical_margin_v_over")),
        ("line_loading", pf.get("canonical_margin_line")),
        ("trafo_loading", pf.get("canonical_margin_trafo")),
    ]
    finite: list[tuple[float, str]] = []
    for family, value in margins:
        margin = _safe_float(value, float("nan"))
        if math.isfinite(margin):
            finite.append((margin, family))
    if not finite:
        return "unknown", str(pf.get("critical_element_id") or "")
    return min(finite, key=lambda item: item[0])[1], str(pf.get("critical_element_id") or "")


def _choose_origin_times(
    step_rows: pd.DataFrame,
    scenario_injections: pd.DataFrame,
    scenario: pd.Series,
    expected_steps: int,
    max_origin_times: int,
) -> list[int]:
    times: list[int] = []
    if not step_rows.empty:
        step = step_rows.copy()
        step["time_index"] = pd.to_numeric(step["time_index"], errors="coerce").fillna(-1).astype(int)
        step["primary_text"] = _series(step, "primary_class_canonical", _series(step, "primary_class", "")).astype(str).str.upper()
        step["stress_sort"] = pd.to_numeric(_series(step, "canonical_stress_score", _series(step, "stress_score", 0.0)), errors="coerce").fillna(0.0)
        stressed = step[step["primary_text"].isin(["NEAR", "VIOLATION", "INFEASIBLE"])].sort_values("stress_sort", ascending=False)
        times.extend(stressed["time_index"].tolist())
    critical_time = scenario.get("critical_time_index_pf", scenario.get("critical_time_index"))
    if critical_time is not None and not pd.isna(critical_time):
        times.append(int(float(critical_time)))
    ev = scenario_injections[_controllable_ev_mask(scenario_injections)].copy()
    if not ev.empty:
        ev_load = ev.groupby("time_index")["p_kw"].sum().sort_values(ascending=False)
        times.extend([int(time_index) for time_index in ev_load.index.tolist()])
    unique = [time for time in dict.fromkeys(times) if 0 <= int(time) < int(expected_steps)]
    if max_origin_times and max_origin_times > 0:
        unique = unique[: int(max_origin_times)]
    return unique


def _choose_candidate_times(
    origin_time: int,
    step_rows: pd.DataFrame,
    scenario_injections: pd.DataFrame,
    expected_steps: int,
    max_shift_steps: int,
    max_candidate_times: int,
) -> list[int]:
    allowed = [time for time in range(int(expected_steps)) if time != int(origin_time)]
    if max_shift_steps and max_shift_steps > 0:
        allowed = [time for time in allowed if abs(time - int(origin_time)) <= int(max_shift_steps)]
    load_by_time = (
        scenario_injections.assign(p_kw_num=pd.to_numeric(_series(scenario_injections, "p_kw", 0.0), errors="coerce").fillna(0.0))
        .groupby("time_index")["p_kw_num"]
        .sum()
        .to_dict()
    )
    step_map: dict[int, dict[str, Any]] = {}
    if not step_rows.empty:
        for row in step_rows.to_dict("records"):
            if row.get("time_index") is None or pd.isna(row.get("time_index")):
                continue
            step_map[int(row["time_index"])] = _pf_from_step(row)

    def sort_key(time_index: int) -> tuple[int, float, float, int]:
        pf = step_map.get(int(time_index), _pf_from_step(None))
        return (
            _class_rank(pf),
            _safe_float(pf.get("canonical_stress_score"), 0.0),
            float(load_by_time.get(time_index, 0.0)),
            abs(int(time_index) - int(origin_time)),
        )

    out = sorted(allowed, key=sort_key)
    if max_candidate_times and max_candidate_times > 0:
        out = out[: int(max_candidate_times)]
    return out


def _find_or_create_target_ev_row(schedule: pd.DataFrame, origin_row: pd.Series, target_time: int) -> int:
    node_id = str(origin_row.get("electrical_node_id"))
    mask = (
        schedule["electrical_node_id"].astype(str).eq(node_id)
        & pd.to_numeric(schedule["time_index"], errors="coerce").fillna(-1).astype(int).eq(int(target_time))
        & _ev_mask(schedule)
    )
    matches = schedule.index[mask].tolist()
    if matches:
        return int(matches[0])
    new_row = origin_row.copy()
    new_row["time_index"] = int(target_time)
    new_row["p_kw"] = 0.0
    new_row["q_kvar"] = 0.0
    new_row["injection_type"] = "ev_shifted_label"
    new_row["controllable"] = True
    new_row["profile_source"] = "opf_shift_label_generator"
    new_row["_opf_shift_generated"] = True
    schedule.loc[len(schedule)] = new_row
    return int(len(schedule) - 1)


def _apply_shift(schedule: pd.DataFrame, origin_idx: int, target_idx: int, shifted_p_kw: float, shifted_q_kvar: float) -> None:
    schedule.loc[origin_idx, "p_kw"] = _safe_float(schedule.loc[origin_idx, "p_kw"], 0.0) - float(shifted_p_kw)
    schedule.loc[origin_idx, "q_kvar"] = _safe_float(schedule.loc[origin_idx, "q_kvar"], 0.0) - float(shifted_q_kvar)
    schedule.loc[target_idx, "p_kw"] = _safe_float(schedule.loc[target_idx, "p_kw"], 0.0) + float(shifted_p_kw)
    schedule.loc[target_idx, "q_kvar"] = _safe_float(schedule.loc[target_idx, "q_kvar"], 0.0) + float(shifted_q_kvar)


def _target_headroom_kw(
    schedule: pd.DataFrame,
    target_idx: int,
    origin_p_kw: float,
    *,
    target_stack_multiplier: float,
) -> tuple[float, float, float]:
    target_existing = max(_safe_float(schedule.loc[target_idx, "p_kw"], 0.0), 0.0)
    charger_max = max(float(origin_p_kw) * float(target_stack_multiplier), float(origin_p_kw), target_existing)
    headroom = max(charger_max - target_existing, 0.0)
    return float(charger_max), float(target_existing), float(headroom)


def _constraint_row(common: dict[str, Any], time_index: int, pf: dict[str, Any]) -> dict[str, Any]:
    voltage_ok = bool(
        _safe_float(pf.get("v_min_pu"), 0.0) >= 0.95 and _safe_float(pf.get("v_max_pu"), 2.0) <= 1.05
    )
    thermal_ok = bool(
        _safe_float(pf.get("max_line_loading_percent"), 1e9) <= 100.0
        and _safe_float(pf.get("max_trafo_loading_percent"), 1e9) <= 100.0
    )
    binding_family, binding_asset = _binding_family(pf)
    return {
        **common,
        "time_index": int(time_index),
        "post_control_pf_converged": bool(pf.get("converged", False)),
        "post_control_v_min_pu": pf.get("v_min_pu"),
        "post_control_v_max_pu": pf.get("v_max_pu"),
        "post_control_max_line_loading_percent": pf.get("max_line_loading_percent"),
        "post_control_max_trafo_loading_percent": pf.get("max_trafo_loading_percent"),
        "post_control_primary_class_canonical": pf.get("primary_class_canonical"),
        "post_control_primary_subclass": pf.get("primary_subclass"),
        "voltage_constraints_satisfied": voltage_ok,
        "thermal_constraints_satisfied": thermal_ok,
        "binding_constraint_family": binding_family,
        "binding_asset_id": binding_asset,
        "objective_component": _objective(pf),
    }


def _total_ev_kwh(injections: pd.DataFrame, time_step_hours: float) -> float:
    ev = injections[_ev_mask(injections)]
    p_kw = pd.to_numeric(_series(ev, "p_kw", 0.0), errors="coerce").fillna(0.0)
    return float(p_kw.sum() * float(time_step_hours))


def _empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _require_existing_files(root: Path, names: tuple[str, ...], label: str) -> Path:
    root = Path(root)
    missing = [str(root / name) for name in names if not (root / name).exists()]
    if not missing:
        return root
    missing_text = "\n  - ".join(missing)
    raise FileNotFoundError(
        f"{label} root is missing required OPF-shift inputs.\n"
        f"Received {label} root: {root}\n"
        f"Missing:\n  - {missing_text}\n\n"
        "Most common cause: PowerShell variables such as $base or $shot were not set in the same terminal "
        "before running the command, so the path collapsed to something like \\topology\\phase3_9. "
        "Either set those variables first or use --implementation-root and --snapshot-id."
    )


def run_opf_shift_labels(
    topology_root: Path,
    scenario_root: Path,
    pf_label_root: Path,
    output_root: Path | None = None,
    *,
    source_vm_pu: float = 1.02,
    expected_steps: int = 48,
    time_step_hours: float = 0.5,
    scenario_filter: str = "stress_or_non_safe",
    max_scenarios: int | None = None,
    max_origin_times: int = 4,
    max_candidate_times: int = 8,
    max_candidate_evaluations: int = 48,
    max_shift_steps: int = 12,
    max_terminal_actions_per_time: int = 8,
    target_stack_multiplier: float = 1.5,
    validate_all_steps: bool = False,
    write_post_pf_details: bool = True,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    topology_root = _require_existing_files(Path(topology_root), REQUIRED_TOPOLOGY_FILES, "topology")
    scenario_root = _require_existing_files(Path(scenario_root), REQUIRED_SCENARIO_FILES, "scenario")
    pf_label_root = _require_existing_files(Path(pf_label_root), REQUIRED_PF_LABEL_FILES, "PF label")
    output_root = output_root or (pf_label_root / OPF_SHIFT_DIR)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    labels_path = pf_label_root / "labels.parquet"
    labels = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
    per_step_path = pf_label_root / "per_step_summary.parquet"
    per_step = pd.read_parquet(per_step_path) if per_step_path.exists() else pd.DataFrame()

    candidates_by_area = candidates.set_index("secondary_area_id").to_dict("index")
    nodes_by_area = {str(area_id): group.copy() for area_id, group in nodes.groupby("secondary_area_id", sort=False)}
    edges_by_area = {str(area_id): group.copy() for area_id, group in edges.groupby("secondary_area_id", sort=False)}
    injections_by_scenario = {str(sid): group.copy() for sid, group in injections.groupby("scenario_id", sort=False)}
    per_step_by_scenario = {str(sid): group.copy() for sid, group in per_step.groupby("scenario_id", sort=False)} if not per_step.empty else {}

    selected = _scenario_filter(manifest, labels, scenario_filter)
    if max_scenarios is not None and int(max_scenarios) > 0:
        selected = selected.head(int(max_scenarios)).copy()

    schedule_rows: list[dict[str, Any]] = []
    terminal_rows: list[dict[str, Any]] = []
    post_node_rows: list[dict[str, Any]] = []
    post_edge_rows: list[dict[str, Any]] = []
    objective_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []

    for _, scenario in selected.iterrows():
        scenario_start = time.perf_counter()
        scenario_id = str(scenario["scenario_id"])
        area_id = str(scenario["secondary_area_id"])
        graph_id = f"{scenario_id}__opf_shift"
        area_nodes = nodes_by_area.get(area_id, pd.DataFrame())
        area_edges = edges_by_area.get(area_id, pd.DataFrame())
        transformer_kva = _safe_float(candidates_by_area.get(area_id, {}).get("onan_kva_total"), 630.0)
        scenario_injections = injections_by_scenario.get(scenario_id, pd.DataFrame(columns=injections.columns)).copy().reset_index(drop=True)
        scenario_injections["_opf_shift_generated"] = False
        step_rows = per_step_by_scenario.get(scenario_id, pd.DataFrame())
        common = {
            "scenario_id": scenario_id,
            "graph_id": graph_id,
            "secondary_area_id": area_id,
        }
        pf_runs = 0
        candidate_evaluations = 0
        origin_times_considered = 0
        candidate_times_considered = 0
        shift_actions = 0
        caveat = (
            "Deterministic PF-validated EV load-shifting OPF labels. "
            "This is a practical AC-PF validated schedule optimizer, not a proof of global AC-OPF optimality."
        )
        if scenario_injections.empty:
            status = "no_injections"
            original_ev_kwh = 0.0
            final_pfs: list[dict[str, Any]] = [_pf_from_step(None)]
            changed_times: set[int] = set()
        elif not allow_incomplete and not _is_complete_sequence(scenario_injections, expected_steps):
            status = "incomplete_timeseries"
            original_ev_kwh = _total_ev_kwh(scenario_injections, time_step_hours)
            final_pfs = [_pf_from_step(None)]
            changed_times = set()
        elif _controllable_ev_mask(scenario_injections).sum() == 0:
            status = "no_controllable_ev"
            original_ev_kwh = 0.0
            final_pfs = [_pf_from_step(row) for row in step_rows.to_dict("records")] if not step_rows.empty else [_pf_from_step(None)]
            changed_times = set()
        else:
            original_ev_kwh = _total_ev_kwh(scenario_injections, time_step_hours)
            schedule = scenario_injections.copy()
            current_pf_by_time = {
                int(row["time_index"]): _pf_from_step(row)
                for row in step_rows.to_dict("records")
                if row.get("time_index") is not None and not pd.isna(row.get("time_index"))
            }
            origin_times = _choose_origin_times(step_rows, scenario_injections, scenario, expected_steps, max_origin_times)
            origin_times_considered = len(origin_times)
            changed_times = set()
            terminal_shift_rank = 0
            for origin_time in origin_times:
                if candidate_evaluations >= int(max_candidate_evaluations):
                    break
                origin_ev = schedule[
                    pd.to_numeric(schedule["time_index"], errors="coerce").fillna(-1).astype(int).eq(int(origin_time))
                    & _controllable_ev_mask(schedule)
                ].copy()
                origin_ev["p_kw_num"] = pd.to_numeric(origin_ev["p_kw"], errors="coerce").fillna(0.0)
                origin_ev = origin_ev.sort_values("p_kw_num", ascending=False).head(int(max_terminal_actions_per_time))
                if origin_ev.empty:
                    continue
                candidate_times = _choose_candidate_times(
                    origin_time,
                    step_rows,
                    scenario_injections,
                    expected_steps,
                    max_shift_steps,
                    max_candidate_times,
                )
                candidate_times_considered += len(candidate_times)
                for origin_idx, origin_row in origin_ev.iterrows():
                    if candidate_evaluations >= int(max_candidate_evaluations):
                        break
                    origin_p_kw = max(_safe_float(schedule.loc[origin_idx, "p_kw"], 0.0), 0.0)
                    if origin_p_kw <= 1e-9:
                        continue
                    origin_q_kvar = _safe_float(schedule.loc[origin_idx, "q_kvar"], 0.0)
                    q_ratio = origin_q_kvar / origin_p_kw if abs(origin_p_kw) > 1e-9 else 0.0
                    best: dict[str, Any] | None = None
                    for target_time in candidate_times:
                        if candidate_evaluations >= int(max_candidate_evaluations):
                            break
                        trial = schedule.copy()
                        target_idx = _find_or_create_target_ev_row(trial, origin_row, int(target_time))
                        charger_max_kw, target_existing_kw, target_headroom_kw = _target_headroom_kw(
                            trial,
                            target_idx,
                            origin_p_kw,
                            target_stack_multiplier=target_stack_multiplier,
                        )
                        shifted_p_kw = min(origin_p_kw, target_headroom_kw)
                        if shifted_p_kw <= 1e-9:
                            continue
                        shifted_q_kvar = shifted_p_kw * q_ratio
                        _apply_shift(trial, int(origin_idx), target_idx, shifted_p_kw, shifted_q_kvar)
                        origin_pf = _pf_with_policy(
                            area_nodes,
                            area_edges,
                            trial[pd.to_numeric(trial["time_index"], errors="coerce").fillna(-1).astype(int).eq(int(origin_time))],
                            transformer_kva,
                            source_vm_pu=source_vm_pu,
                            scenario_id=scenario_id,
                            secondary_area_id=area_id,
                            time_index=int(origin_time),
                        )
                        target_pf = _pf_with_policy(
                            area_nodes,
                            area_edges,
                            trial[pd.to_numeric(trial["time_index"], errors="coerce").fillna(-1).astype(int).eq(int(target_time))],
                            transformer_kva,
                            source_vm_pu=source_vm_pu,
                            scenario_id=scenario_id,
                            secondary_area_id=area_id,
                            time_index=int(target_time),
                        )
                        candidate_evaluations += 1
                        pf_runs += 2
                        before_obj = _objective(current_pf_by_time.get(int(origin_time), _pf_from_step(None))) + _objective(
                            current_pf_by_time.get(int(target_time), _pf_from_step(None))
                        )
                        after_obj = _objective(origin_pf, shift_distance_steps=int(target_time) - int(origin_time)) + _objective(
                            target_pf,
                            shift_distance_steps=int(target_time) - int(origin_time),
                        )
                        improves = after_obj < (before_obj - 1e-6)
                        if not improves:
                            continue
                        candidate = {
                            "trial": trial,
                            "target_idx": target_idx,
                            "target_time": int(target_time),
                            "shifted_p_kw": float(shifted_p_kw),
                            "shifted_q_kvar": float(shifted_q_kvar),
                            "origin_pf": origin_pf,
                            "target_pf": target_pf,
                            "objective": float(after_obj),
                            "charger_max_kw": charger_max_kw,
                            "target_existing_kw": target_existing_kw,
                            "target_headroom_kw": target_headroom_kw,
                        }
                        if best is None or candidate["objective"] < best["objective"]:
                            best = candidate
                    if best is None:
                        continue
                    schedule = best["trial"]
                    current_pf_by_time[int(origin_time)] = best["origin_pf"]
                    current_pf_by_time[int(best["target_time"])] = best["target_pf"]
                    changed_times.update({int(origin_time), int(best["target_time"])})
                    terminal_shift_rank += 1
                    shift_actions += 1
                    terminal_rows.append(
                        {
                            **common,
                            "controllable_terminal_id": origin_row.get("electrical_node_id"),
                            "injection_type": origin_row.get("injection_type"),
                            "original_time_index": int(origin_time),
                            "candidate_time_index": int(best["target_time"]),
                            "original_ev_p_kw": float(origin_p_kw),
                            "original_ev_q_kvar": float(origin_q_kvar),
                            "optimized_origin_ev_p_kw": _safe_float(schedule.loc[origin_idx, "p_kw"], 0.0),
                            "optimized_origin_ev_q_kvar": _safe_float(schedule.loc[origin_idx, "q_kvar"], 0.0),
                            "optimized_candidate_ev_p_kw": _safe_float(schedule.loc[best["target_idx"], "p_kw"], 0.0),
                            "optimized_candidate_ev_q_kvar": _safe_float(schedule.loc[best["target_idx"], "q_kvar"], 0.0),
                            "shifted_p_kw": float(best["shifted_p_kw"]),
                            "shifted_q_kvar": float(best["shifted_q_kvar"]),
                            "shift_delta_steps": int(best["target_time"]) - int(origin_time),
                            "time_step_hours": float(time_step_hours),
                            "energy_shifted_kwh": float(best["shifted_p_kw"] * float(time_step_hours)),
                            "served_energy_kwh": float(best["shifted_p_kw"] * float(time_step_hours)),
                            "unserved_energy_kwh": 0.0,
                            "charger_max_kw": float(best["charger_max_kw"]),
                            "target_existing_ev_kw": float(best["target_existing_kw"]),
                            "target_headroom_kw": float(best["target_headroom_kw"]),
                            "user_window_satisfied": bool(
                                abs(int(best["target_time"]) - int(origin_time)) <= int(max_shift_steps)
                                if max_shift_steps and max_shift_steps > 0
                                else True
                            ),
                            "charger_power_satisfied": bool(
                                _safe_float(schedule.loc[best["target_idx"], "p_kw"], 0.0)
                                <= float(best["charger_max_kw"]) + 1e-9
                            ),
                            "energy_conservation_satisfied": True,
                            "post_origin_primary_class_canonical": best["origin_pf"].get("primary_class_canonical"),
                            "post_candidate_primary_class_canonical": best["target_pf"].get("primary_class_canonical"),
                            "terminal_shift_rank": int(terminal_shift_rank),
                            "status": "shift_accepted",
                        }
                    )
            validation_times = set(range(int(expected_steps))) if validate_all_steps else set(changed_times)
            if not validation_times:
                validation_times = set(origin_times[:1])
            final_pfs = []
            for time_index in sorted(validation_times):
                pf = _pf_with_policy(
                    area_nodes,
                    area_edges,
                    schedule[pd.to_numeric(schedule["time_index"], errors="coerce").fillna(-1).astype(int).eq(int(time_index))],
                    transformer_kva,
                    source_vm_pu=source_vm_pu,
                    scenario_id=scenario_id,
                    secondary_area_id=area_id,
                    time_index=int(time_index),
                    return_details=write_post_pf_details,
                )
                pf_runs += 1
                final_pfs.append(pf)
                if bool(pf.get("converged")) and write_post_pf_details:
                    post_node_rows.extend(pf.get("pf_node_labels", []))
                    post_edge_rows.extend(pf.get("pf_edge_labels", []))
            worst_final = _worst_pf(final_pfs)
            all_safe = all(str(pf.get("primary_class_canonical")).upper() == "SAFE" for pf in final_pfs)
            if shift_actions == 0:
                pre_worst = _worst_pf([_pf_from_step(row) for row in step_rows.to_dict("records")]) if not step_rows.empty else worst_final
                status = "already_safe" if str(pre_worst.get("primary_class_canonical")).upper() == "SAFE" else "no_feasible_shift_found"
            elif all_safe:
                status = "shift_plan_found"
            else:
                status = "partial_shift_plan"

        if "final_pfs" not in locals():
            final_pfs = []
        worst = _worst_pf(final_pfs)
        validation_time_count = len(final_pfs)
        for pf in final_pfs:
            time_value = int(_safe_float(pf.get("time_index"), -1)) if pf.get("time_index") is not None else -1
            constraint_rows.append(_constraint_row(common, time_value, pf))
        constraints_for_scenario = [row for row in constraint_rows if row["scenario_id"] == scenario_id]
        voltage_ok = all(bool(row["voltage_constraints_satisfied"]) for row in constraints_for_scenario) if constraints_for_scenario else False
        thermal_ok = all(bool(row["thermal_constraints_satisfied"]) for row in constraints_for_scenario) if constraints_for_scenario else False
        all_pf_converged = all(bool(row["post_control_pf_converged"]) for row in constraints_for_scenario) if constraints_for_scenario else False
        shifted_kwh = sum(float(row["energy_shifted_kwh"]) for row in terminal_rows if row["scenario_id"] == scenario_id)
        curtailment_kwh = 0.0
        served_kwh = float(original_ev_kwh) - curtailment_kwh
        unserved_kwh = curtailment_kwh
        energy_error = abs(float(original_ev_kwh) - float(served_kwh) - float(unserved_kwh))
        energy_ok = bool(energy_error <= 1e-6)
        post_feasible = bool(voltage_ok and thermal_ok and all_pf_converged and str(worst.get("primary_class_canonical")).upper() == "SAFE")
        valid_for_training = bool(status in {"already_safe", "shift_plan_found", "partial_shift_plan"} and energy_ok and all_pf_converged)
        binding_family, binding_asset = _binding_family(worst)
        components = _objective_components(worst, unserved_kwh=unserved_kwh)
        shift_distance_penalty = sum(
            abs(int(row["shift_delta_steps"])) * 0.01 for row in terminal_rows if row["scenario_id"] == scenario_id
        )
        objective_total = float(components["objective_total"] + shift_distance_penalty)
        objective_rows.append(
            {
                **common,
                "objective_total": objective_total,
                "voltage_penalty": components["voltage_penalty"],
                "thermal_penalty": components["thermal_penalty"],
                "unserved_energy_penalty": components["unserved_energy_penalty"],
                "shift_distance_penalty": float(shift_distance_penalty),
                "stress_penalty": components["stress_penalty"],
                "shifted_energy_kwh": float(shifted_kwh),
                "served_energy_kwh": float(served_kwh),
                "unserved_energy_kwh": float(unserved_kwh),
            }
        )
        pre_worst = _worst_pf([_pf_from_step(row) for row in step_rows.to_dict("records")]) if not step_rows.empty else _pf_from_step(None)
        schedule_rows.append(
            {
                **common,
                "scenario_family": scenario.get("scenario_family"),
                "opf_shift_contract_version": OPF_SHIFT_CONTRACT_VERSION,
                "class_policy_version": CLASS_POLICY_VERSION,
                "opf_shift_status": status,
                "selection_category": scenario.get("opf_shift_selection_category", scenario_filter),
                "expected_steps": int(expected_steps),
                "time_step_hours": float(time_step_hours),
                "source_vm_pu": float(source_vm_pu),
                "pre_control_primary_class": scenario.get("primary_class"),
                "pre_control_primary_class_canonical": pre_worst.get("primary_class_canonical"),
                "pre_control_primary_subclass": pre_worst.get("primary_subclass"),
                "post_shift_primary_class_canonical": worst.get("primary_class_canonical"),
                "post_shift_primary_subclass": worst.get("primary_subclass"),
                "post_shift_feasible": post_feasible,
                "voltage_constraints_satisfied": voltage_ok,
                "thermal_constraints_satisfied": thermal_ok,
                "energy_constraints_satisfied": energy_ok,
                "all_validation_pf_converged": all_pf_converged,
                "total_original_ev_kwh": float(original_ev_kwh),
                "total_shifted_ev_kwh": float(shifted_kwh),
                "total_curtailed_ev_kwh": float(curtailment_kwh),
                "total_served_ev_kwh": float(served_kwh),
                "total_unserved_ev_kwh": float(unserved_kwh),
                "energy_conservation_error_kwh": float(energy_error),
                "shifted_terminal_count": int(
                    len({row["controllable_terminal_id"] for row in terminal_rows if row["scenario_id"] == scenario_id})
                ),
                "changed_time_count": int(len(changed_times)),
                "validation_time_count": int(validation_time_count),
                "pf_runs_used": int(pf_runs),
                "candidate_evaluations": int(candidate_evaluations),
                "objective_total": objective_total,
                "binding_constraint_family": binding_family,
                "binding_asset_id": binding_asset,
                "opf_shift_valid_for_training": valid_for_training,
                "regression_eligible": bool(valid_for_training and str(worst.get("primary_class_canonical")).upper() != "INFEASIBLE"),
                "classification_eligible": True,
                "caveat": caveat,
            }
        )
        solver_rows.append(
            {
                **common,
                "opf_shift_contract_version": OPF_SHIFT_CONTRACT_VERSION,
                "opf_shift_status": status,
                "method": "greedy_energy_preserving_time_shift_with_ac_pf_acceptance",
                "expected_steps": int(expected_steps),
                "origin_times_considered": int(origin_times_considered),
                "candidate_times_considered": int(candidate_times_considered),
                "shift_actions_accepted": int(shift_actions),
                "pf_runs_used": int(pf_runs),
                "candidate_evaluations": int(candidate_evaluations),
                "max_origin_times": int(max_origin_times),
                "max_candidate_times": int(max_candidate_times),
                "max_candidate_evaluations": int(max_candidate_evaluations),
                "max_shift_steps": int(max_shift_steps),
                "target_stack_multiplier": float(target_stack_multiplier),
                "validate_all_steps": bool(validate_all_steps),
                "post_shift_feasible": post_feasible,
                "opf_shift_valid_for_training": valid_for_training,
                "runtime_seconds": float(time.perf_counter() - scenario_start),
                "caveat": caveat,
            }
        )
        if len(schedule_rows) % 5 == 0:
            print(f"OPF shift scenarios: {len(schedule_rows)}/{len(selected)}", flush=True)

    schedule_df = pd.DataFrame(schedule_rows).reindex(columns=SCHEDULE_COLUMNS)
    terminal_df = pd.DataFrame(terminal_rows).reindex(columns=TERMINAL_COLUMNS)
    node_df = pd.DataFrame(post_node_rows)
    edge_df = pd.DataFrame(post_edge_rows)
    objective_df = pd.DataFrame(objective_rows).reindex(columns=OBJECTIVE_COLUMNS)
    constraint_df = pd.DataFrame(constraint_rows).reindex(columns=CONSTRAINT_COLUMNS)
    solver_df = pd.DataFrame(solver_rows).reindex(columns=SOLVER_COLUMNS)
    if node_df.empty:
        node_df = _empty_frame(["scenario_id", "graph_id", "secondary_area_id", "time_index"])
    if edge_df.empty:
        edge_df = _empty_frame(["scenario_id", "graph_id", "secondary_area_id", "time_index"])

    schedule_df.to_parquet(output_root / "opf_shift_schedule_labels.parquet", index=False)
    terminal_df.to_parquet(output_root / "opf_shift_terminal_labels.parquet", index=False)
    node_df.to_parquet(output_root / "opf_shift_post_pf_node_labels.parquet", index=False)
    edge_df.to_parquet(output_root / "opf_shift_post_pf_edge_labels.parquet", index=False)
    objective_df.to_parquet(output_root / "opf_shift_objective_labels.parquet", index=False)
    constraint_df.to_parquet(output_root / "opf_shift_constraint_labels.parquet", index=False)
    solver_df.to_parquet(output_root / "opf_shift_solver_status.parquet", index=False)

    validation = validate_opf_shift_contract(output_root)
    report = {
        "artifact": "pylovo_backbone_uprn_simbench_opf_shift_labels",
        "generated_at_utc": now_utc(),
        "contract_version": OPF_SHIFT_CONTRACT_VERSION,
        "scenario_filter": scenario_filter,
        "requested_scenario_count": int(len(selected)),
        "schedule_label_count": int(len(schedule_df)),
        "terminal_label_count": int(len(terminal_df)),
        "valid_for_training_count": int(schedule_df["opf_shift_valid_for_training"].fillna(False).astype(bool).sum())
        if not schedule_df.empty
        else 0,
        "status_distribution": schedule_df.get("opf_shift_status", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "post_class_distribution": schedule_df.get("post_shift_primary_class_canonical", pd.Series(dtype=str))
        .astype(str)
        .value_counts()
        .to_dict(),
        "total_pf_runs_used": int(schedule_df.get("pf_runs_used", pd.Series(dtype=float)).fillna(0).sum())
        if not schedule_df.empty
        else 0,
        "runtime_seconds": float(time.perf_counter() - start),
        "validation_pass": bool(validation.get("pass")),
        "caveat": (
            "Energy-preserving EV load-shift OPF labels with AC-PF validation. "
            "Use as final OPF training contract; retain global-optimality caveat."
        ),
    }
    write_json(output_root / "opf_shift_report.json", report)
    _write_report_md(output_root / "opf_shift_report.md", report)
    return {
        "opf_shift_schedule_labels": schedule_df,
        "opf_shift_terminal_labels": terminal_df,
        "opf_shift_post_pf_node_labels": node_df,
        "opf_shift_post_pf_edge_labels": edge_df,
        "opf_shift_objective_labels": objective_df,
        "opf_shift_constraint_labels": constraint_df,
        "opf_shift_solver_status": solver_df,
        "validation": validation,
        "report": report,
    }


def _write_report_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Final OPF Shift Label Report",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Contract: `{report['contract_version']}`",
        f"- Scenarios: `{report['schedule_label_count']}`",
        f"- Terminal labels: `{report['terminal_label_count']}`",
        f"- Valid for training: `{report['valid_for_training_count']}`",
        f"- Total PF runs used: `{report['total_pf_runs_used']}`",
        f"- Runtime seconds: `{report['runtime_seconds']:.2f}`",
        f"- Validation pass: `{report['validation_pass']}`",
        f"- Status distribution: `{report['status_distribution']}`",
        f"- Post class distribution: `{report['post_class_distribution']}`",
        "",
        f"Caveat: {report['caveat']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-root", type=Path, default=None)
    parser.add_argument("--scenario-root", type=Path, default=None)
    parser.add_argument("--pf-label-root", type=Path, default=None)
    parser.add_argument(
        "--implementation-root",
        type=Path,
        default=None,
        help="Convenience root containing topology/phase3_9, scenario_factory, and solver folders.",
    )
    parser.add_argument(
        "--snapshot-id",
        default="",
        help="Snapshot id with or without the 'snapshot=' prefix. Used with --implementation-root.",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--expected-steps", type=int, default=48)
    parser.add_argument("--time-step-hours", type=float, default=0.5)
    parser.add_argument(
        "--scenario-filter",
        choices=["stress_or_non_safe", "near_violation", "violation", "safe_high_ev", "all"],
        default="stress_or_non_safe",
    )
    parser.add_argument("--max-scenarios", type=int, default=20)
    parser.add_argument("--max-origin-times", type=int, default=4, help="0 means all selected non-safe/high-EV origin times.")
    parser.add_argument("--max-candidate-times", type=int, default=8)
    parser.add_argument("--max-candidate-evaluations", type=int, default=48)
    parser.add_argument("--max-shift-steps", type=int, default=12)
    parser.add_argument("--max-terminal-actions-per-time", type=int, default=8)
    parser.add_argument("--target-stack-multiplier", type=float, default=1.5)
    parser.add_argument("--validate-all-steps", action="store_true")
    parser.add_argument("--no-post-pf-details", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def _snapshot_dir(snapshot_id: str) -> str:
    text = str(snapshot_id or "").strip()
    if not text:
        return ""
    return text if text.startswith("snapshot=") else f"snapshot={text}"


def _resolve_cli_roots(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    topology_root = args.topology_root
    scenario_root = args.scenario_root
    pf_label_root = args.pf_label_root
    if args.implementation_root is not None and args.snapshot_id:
        implementation_root = Path(args.implementation_root)
        snapshot_dir = _snapshot_dir(args.snapshot_id)
        topology_root = topology_root or implementation_root / "topology" / "phase3_9" / snapshot_dir
        scenario_root = scenario_root or implementation_root / "scenario_factory" / snapshot_dir
        pf_label_root = pf_label_root or implementation_root / "solver" / snapshot_dir
    missing_args = [
        name
        for name, value in {
            "--topology-root": topology_root,
            "--scenario-root": scenario_root,
            "--pf-label-root": pf_label_root,
        }.items()
        if value is None
    ]
    if missing_args:
        raise SystemExit(
            "Missing root arguments: "
            + ", ".join(missing_args)
            + ". Provide the three explicit roots, or use --implementation-root plus --snapshot-id."
        )
    return Path(topology_root), Path(scenario_root), Path(pf_label_root)


def main() -> int:
    args = parse_args()
    topology_root, scenario_root, pf_label_root = _resolve_cli_roots(args)
    result = run_opf_shift_labels(
        topology_root=topology_root,
        scenario_root=scenario_root,
        pf_label_root=pf_label_root,
        output_root=args.output_root,
        source_vm_pu=float(args.source_vm_pu),
        expected_steps=int(args.expected_steps),
        time_step_hours=float(args.time_step_hours),
        scenario_filter=args.scenario_filter,
        max_scenarios=args.max_scenarios,
        max_origin_times=args.max_origin_times,
        max_candidate_times=args.max_candidate_times,
        max_candidate_evaluations=args.max_candidate_evaluations,
        max_shift_steps=args.max_shift_steps,
        max_terminal_actions_per_time=args.max_terminal_actions_per_time,
        target_stack_multiplier=args.target_stack_multiplier,
        validate_all_steps=bool(args.validate_all_steps),
        write_post_pf_details=not bool(args.no_post_pf_details),
        allow_incomplete=bool(args.allow_incomplete),
    )
    print(json.dumps(result["report"], indent=2, default=str))
    return 0 if result["validation"].get("pass") else 2


if __name__ == "__main__":
    raise SystemExit(main())
