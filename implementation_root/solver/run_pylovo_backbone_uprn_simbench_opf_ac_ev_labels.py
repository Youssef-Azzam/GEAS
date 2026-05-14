"""Generate solver-backed AC EV OPF labels for V3 all48 scenarios.

The workflow has two engines:

* ``single_step_ac_opf`` uses pandapower OPF at the selected critical timestep
  for evidence/debugging.
* ``all48_radial_branch_flow_socp`` solves a radial branch-flow SOCP
  relaxation over all 48 timesteps when CVXPY plus a conic solver are
  available, then accepts training rows only after nonlinear AC-PF validation.

The implementation deliberately keeps heuristic ``opf_shift`` separate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.solver.opf_ac_ev_contract import (  # noqa: E402
    EXACTNESS_STATUS,
    OPF_AC_EV_CONTRACT_VERSION,
    OPF_AC_EV_DIR,
    OPF_CONSTRAINT_POLICY_VERSION,
    base_label_record,
    empty_frame,
    now_utc,
    required_columns_by_file,
    summarize_contract,
    validate_opf_ac_ev_contract,
    write_report,
)
from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import (  # noqa: E402
    _build_net,
    _run_single_pf,
    _safe_float,
)
from implementation_root.surrogate.pf_opf_v2.class_policy import (  # noqa: E402
    CLASS_POLICY_VERSION,
    canonical_class_record,
)


REQUIRED_TOPOLOGY_FILES = (
    "electrical_nodes.parquet",
    "electrical_edges.parquet",
    "topology_candidates.parquet",
)
REQUIRED_SCENARIO_FILES = (
    "scenario_manifest.parquet",
    "injection_timeseries.parquet",
)
REQUIRED_PF_LABEL_FILES = (
    "labels.parquet",
    "per_step_summary.parquet",
)

KNOWN_TOPOLOGY_DEFERRED_AREA_SUFFIXES = {
    "LPN-S000000040007",
    "LPN-S000000040009",
    "LPN-S000000044220",
}

KNOWN_OPF_PRIORITY_AREA_SUFFIXES = {
    "LPN-S000000040001",
    "LPN-S000000040002",
    "LPN-S000000040003",
    "LPN-S000000040006",
    "LPN-S000000040010",
    "LPN-S000000044228",
    "LPN-S000000044233",
}


def _format_duration(seconds: float | int | None) -> str:
    if seconds is None or not math.isfinite(float(seconds)):
        return "unknown"
    seconds = max(0, int(round(float(seconds))))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class _LoopEtaTracker:
    def __init__(self, total: int, historical_seconds: float | None = None) -> None:
        self.total = max(int(total), 0)
        self.historical_seconds = (
            float(historical_seconds)
            if historical_seconds is not None and math.isfinite(float(historical_seconds)) and float(historical_seconds) > 0
            else None
        )
        self.started_at = time.perf_counter()
        self.durations: list[float] = []

    def update(self, duration_seconds: float) -> dict[str, float]:
        self.durations.append(float(max(duration_seconds, 0.0)))
        return self.snapshot()

    def eta_seconds(self) -> float:
        seconds = self.weighted_avg_seconds()
        if seconds is None:
            return float("nan")
        return seconds * max(self.total - len(self.durations), 0)

    def avg_seconds(self) -> float | None:
        if self.durations:
            return float(np.mean(self.durations))
        return self.historical_seconds

    def weighted_avg_seconds(self) -> float | None:
        if self.durations:
            weights = np.arange(1, len(self.durations) + 1, dtype=float)
            return float(np.average(np.asarray(self.durations, dtype=float), weights=weights))
        return self.historical_seconds

    def snapshot(self) -> dict[str, float]:
        completed = len(self.durations)
        elapsed = time.perf_counter() - self.started_at
        avg = self.avg_seconds()
        weighted = self.weighted_avg_seconds()
        eta = weighted * max(self.total - completed, 0) if weighted is not None else float("nan")
        return {
            "completed": float(completed),
            "total": float(self.total),
            "remaining": float(max(self.total - completed, 0)),
            "last_seconds": float(self.durations[-1]) if self.durations else float("nan"),
            "avg_seconds": float(avg) if avg is not None else float("nan"),
            "weighted_avg_seconds": float(weighted) if weighted is not None else float("nan"),
            "elapsed_seconds": float(elapsed),
            "eta_seconds": float(eta),
            "estimated_total_seconds": float(elapsed + eta) if math.isfinite(eta) else float("nan"),
        }


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp_utc": now_utc(), **payload}, default=str) + "\n")


def _load_solver_eta_seed(output_root: Path, engine: str) -> float | None:
    summary_path = output_root / "opf_ac_ev_progress_eta_summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if str(summary.get("engine", "")) != str(engine):
        return None
    value = summary.get("weighted_avg_seconds_per_scenario") or summary.get("avg_seconds_per_scenario")
    try:
        value = float(value)
    except Exception:
        return None
    return value if math.isfinite(value) and value > 0 else None


@dataclass(frozen=True)
class OpfConstraintPolicy:
    version: str = OPF_CONSTRAINT_POLICY_VERSION
    v_min_hard: float = 0.95
    v_max_hard: float = 1.05
    line_max_percent: float = 100.0
    trafo_max_percent: float = 100.0
    socp_tight_slack_tolerance: float = 1e-4
    post_pf_validation_tolerance: float = 1e-6


@dataclass(frozen=True)
class PerUnitBase:
    s_base_mva: float
    v_base_kv: float
    z_base_ohm: float
    i_base_ka: float


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _str_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _require_existing_files(root: Path, names: tuple[str, ...], label: str) -> Path:
    root = Path(root)
    missing = [str(root / name) for name in names if not (root / name).exists()]
    if not missing:
        return root
    missing_text = "\n  - ".join(missing)
    raise FileNotFoundError(
        f"{label} root is missing required AC OPF inputs.\n"
        f"Received {label} root: {root}\n"
        f"Missing:\n  - {missing_text}\n\n"
        "If this path collapsed to something like \\topology\\phase3_9, set the "
        "PowerShell variables in the same terminal or pass explicit roots."
    )


def _load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {str(item) for item in payload}
    if isinstance(payload, dict):
        return {str(item) for item in payload.get("completed_scenarios", [])}
    return set()


def _write_completed(path: Path, completed: set[str]) -> None:
    write_json(path, sorted(completed))


def _append_failure(path: Path, row: dict[str, Any]) -> None:
    frame = pd.DataFrame([row])
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path)
        frame = pd.concat([existing, frame], ignore_index=True)
    required = list(required_columns_by_file()["failed_scenarios.csv"])
    for column in required:
        if column not in frame.columns:
            frame[column] = None
    frame[required].to_csv(path, index=False)


def _is_ev_mask(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index)
    injection_type = frame.get("injection_type", pd.Series("", index=frame.index)).astype(str).str.lower()
    synthetic = frame.get("synthetic_ev_session", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    return injection_type.str.contains("ev", regex=False) | synthetic


def _is_controllable_ev_mask(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index)
    controllable = frame.get("controllable", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    return _is_ev_mask(frame) & controllable


def _total_ev_kwh(frame: pd.DataFrame, time_step_hours: float) -> float:
    mask = _is_controllable_ev_mask(frame)
    if frame.empty or not bool(mask.any()):
        return 0.0
    return float(pd.to_numeric(frame.loc[mask, "p_kw"], errors="coerce").fillna(0.0).clip(lower=0.0).sum() * time_step_hours)


def _is_complete_sequence(frame: pd.DataFrame, expected_steps: int) -> bool:
    if frame.empty or "time_index" not in frame.columns:
        return False
    steps = set(pd.to_numeric(frame["time_index"], errors="coerce").dropna().astype(int).tolist())
    return steps == set(range(int(expected_steps)))


def _scenario_family(row: pd.Series | dict[str, Any]) -> str | None:
    value = row.get("scenario_family") if hasattr(row, "get") else None
    return None if value is None or pd.isna(value) else str(value)


def _area_suffix(area_id: Any) -> str:
    text = str(area_id)
    return text.split(":")[-1]


def _normalize_area_set(values: list[str] | tuple[str, ...] | set[str] | None) -> set[str]:
    out: set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        out.add(text)
        out.add(_area_suffix(text))
    return out


def annotate_opf_eligibility(
    scenarios: pd.DataFrame,
    *,
    skip_known_bad_areas: bool = False,
    skip_area_ids: list[str] | tuple[str, ...] | set[str] | None = None,
    only_area_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> pd.DataFrame:
    annotated = scenarios.copy()
    if annotated.empty:
        for column in ("opf_eligibility_status", "opf_eligibility_reason", "selected_for_run", "opf_priority_area"):
            annotated[column] = []
        return annotated
    skip_ids = _normalize_area_set(skip_area_ids)
    only_ids = _normalize_area_set(only_area_ids)
    statuses: list[str] = []
    reasons: list[str] = []
    selected: list[bool] = []
    priorities: list[bool] = []
    for area_id in annotated["secondary_area_id"].astype(str):
        suffix = _area_suffix(area_id)
        is_priority = suffix in KNOWN_OPF_PRIORITY_AREA_SUFFIXES
        priorities.append(bool(is_priority))
        if only_ids and area_id not in only_ids and suffix not in only_ids:
            statuses.append("deferred_not_in_requested_area_filter")
            reasons.append("area excluded by only-area-id filter")
            selected.append(False)
        elif area_id in skip_ids or suffix in skip_ids:
            statuses.append("deferred_manual_area_filter")
            reasons.append("area excluded by skip-area-id filter")
            selected.append(False)
        elif skip_known_bad_areas and suffix in KNOWN_TOPOLOGY_DEFERRED_AREA_SUFFIXES:
            statuses.append("deferred_topology_not_connected")
            reasons.append("known canary topology issue: required nodes outside radial source component")
            selected.append(False)
        else:
            statuses.append("eligible_for_socp")
            reasons.append("")
            selected.append(True)
    annotated["opf_eligibility_status"] = statuses
    annotated["opf_eligibility_reason"] = reasons
    annotated["selected_for_run"] = selected
    annotated["opf_priority_area"] = priorities
    return annotated


def filter_scenarios_for_opf_eligibility(
    scenarios: pd.DataFrame,
    *,
    skip_known_bad_areas: bool = False,
    skip_area_ids: list[str] | tuple[str, ...] | set[str] | None = None,
    only_area_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    annotated = annotate_opf_eligibility(
        scenarios,
        skip_known_bad_areas=skip_known_bad_areas,
        skip_area_ids=skip_area_ids,
        only_area_ids=only_area_ids,
    )
    selected = annotated.loc[annotated["selected_for_run"].fillna(False).astype(bool)].copy()
    if "opf_priority_area" in selected.columns:
        selected = selected.sort_values(["opf_priority_area"], ascending=False, kind="mergesort")
    return selected.reset_index(drop=True), annotated.reset_index(drop=True)


def _canonical_node_key(node_id: Any) -> str:
    text = str(node_id)
    parts = text.split(":")
    for marker in ("service_terminal", "road_node", "edge", "public_ev_terminal"):
        if marker in parts:
            idx = parts.index(marker)
            suffix = parts[idx + 1] if idx + 1 < len(parts) else ""
            return f"{marker}:{suffix}"
    for marker in ("lv_transformer_bus", "transformer_bus"):
        if marker in parts or text.endswith(marker):
            return marker
    return text


def align_injection_node_ids(area_nodes: pd.DataFrame, scenario_injections: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map scenario injection node ids to the topology ids for the same area.

    Some recovered roots mix scenario rows from one topology candidate with a
    later recovered topology candidate.  The physical terminal suffix is stable
    even when the long topology-candidate prefix changes, so we repair only
    one-to-one suffix matches and report everything else.
    """

    if scenario_injections.empty or "electrical_node_id" not in scenario_injections.columns:
        return scenario_injections.copy(), {"remapped_node_count": 0, "unmatched_node_count": 0}
    topology_ids = set(area_nodes.get("electrical_node_id", pd.Series(dtype=str)).astype(str))
    alias: dict[str, str] = {}
    ambiguous: set[str] = set()
    for node_id in topology_ids:
        key = _canonical_node_key(node_id)
        if key in alias and alias[key] != node_id:
            ambiguous.add(key)
        else:
            alias[key] = node_id
    for key in ambiguous:
        alias.pop(key, None)
    out = scenario_injections.copy()
    remapped_nodes: dict[str, str] = {}
    unmatched: set[str] = set()
    for node_id in out["electrical_node_id"].astype(str).unique():
        if node_id in topology_ids:
            continue
        mapped = alias.get(_canonical_node_key(node_id))
        if mapped is None:
            unmatched.add(node_id)
            continue
        remapped_nodes[node_id] = mapped
    if remapped_nodes:
        out["electrical_node_id"] = out["electrical_node_id"].astype(str).replace(remapped_nodes)
    return out, {
        "remapped_node_count": int(len(remapped_nodes)),
        "unmatched_node_count": int(len(unmatched)),
        "remapped_node_examples": dict(list(remapped_nodes.items())[:5]),
        "unmatched_node_examples": sorted(unmatched)[:5],
        "ambiguous_alias_count": int(len(ambiguous)),
    }


def _root_id(path: Path) -> str:
    text = Path(path).name
    return text.removeprefix("snapshot=")


def _pre_class_for_scenario(labels_by_scenario: dict[str, dict[str, Any]], scenario_id: str) -> dict[str, Any]:
    row = labels_by_scenario.get(str(scenario_id), {})
    return {
        "primary_class_canonical": row.get("primary_class_canonical", row.get("primary_class")),
        "primary_subclass": row.get("primary_subclass"),
        "v_min_pu": _finite_or_none(row.get("v_min_pu")),
        "v_max_pu": _finite_or_none(row.get("v_max_pu")),
        "max_line_loading_percent": _finite_or_none(row.get("max_line_loading_percent")),
        "max_trafo_loading_percent": _finite_or_none(row.get("max_trafo_loading_percent")),
    }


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
        pf_mode_used="opf_ac_ev_post_control",
        pf_dataset_view="OPF_AC_EV_POST_CONTROL",
    )
    record = canonical_class_record(
        pf.get("v_min_pu"),
        pf.get("v_max_pu"),
        pf.get("max_line_loading_percent"),
        pf.get("max_trafo_loading_percent"),
        pf_converged=pf.get("converged", False),
    )
    pf.update(record)
    return pf


def _constraints_satisfied(pf: dict[str, Any], policy: OpfConstraintPolicy) -> tuple[bool, bool, bool]:
    converged = bool(pf.get("converged", pf.get("pf_converged", False)))
    v_min = _safe_float(pf.get("v_min_pu"), np.nan)
    v_max = _safe_float(pf.get("v_max_pu"), np.nan)
    line = _safe_float(pf.get("max_line_loading_percent"), np.nan)
    trafo = _safe_float(pf.get("max_trafo_loading_percent"), np.nan)
    voltage_ok = bool(converged and math.isfinite(v_min) and math.isfinite(v_max) and v_min >= policy.v_min_hard and v_max <= policy.v_max_hard)
    thermal_ok = bool(
        converged
        and (not math.isfinite(line) or line <= policy.line_max_percent)
        and (not math.isfinite(trafo) or trafo <= policy.trafo_max_percent)
    )
    return converged, voltage_ok, thermal_ok


def _read_inputs(topology_root: Path, scenario_root: Path, pf_label_root: Path) -> dict[str, Any]:
    topology_root = _require_existing_files(topology_root, REQUIRED_TOPOLOGY_FILES, "topology")
    scenario_root = _require_existing_files(scenario_root, REQUIRED_SCENARIO_FILES, "scenario")
    pf_label_root = _require_existing_files(pf_label_root, REQUIRED_PF_LABEL_FILES, "PF label")
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    labels = pd.read_parquet(pf_label_root / "labels.parquet")
    per_step = pd.read_parquet(pf_label_root / "per_step_summary.parquet")
    return {
        "nodes": nodes,
        "edges": edges,
        "candidates": candidates,
        "manifest": manifest,
        "injections": injections,
        "labels": labels,
        "per_step": per_step,
    }


def select_scenarios(
    manifest: pd.DataFrame,
    labels: pd.DataFrame,
    injections: pd.DataFrame,
    *,
    sampling_strategy: str = "mixed_opf_training",
    stress_share: float = 0.70,
    high_ev_safe_share: float = 0.20,
    ordinary_safe_share: float = 0.10,
    max_scenarios: int | None = None,
) -> pd.DataFrame:
    """Select OPF label scenarios without biasing the dataset to only failures."""

    merged = manifest.copy()
    if "scenario_id" not in merged.columns:
        raise ValueError("scenario_manifest must contain scenario_id")
    label_cols = [
        "scenario_id",
        "primary_class_canonical",
        "primary_subclass",
        "v_min_pu",
        "max_line_loading_percent",
        "max_trafo_loading_percent",
    ]
    present_label_cols = [column for column in label_cols if column in labels.columns]
    if present_label_cols:
        merged = merged.merge(labels[present_label_cols].drop_duplicates("scenario_id"), on="scenario_id", how="left")
    ev_totals = (
        injections.loc[_is_controllable_ev_mask(injections)]
        .groupby("scenario_id", sort=False)["p_kw"]
        .sum()
        .rename("controllable_ev_kw_sum")
        .reset_index()
    )
    merged = merged.merge(ev_totals, on="scenario_id", how="left")
    merged["controllable_ev_kw_sum"] = pd.to_numeric(merged["controllable_ev_kw_sum"], errors="coerce").fillna(0.0)
    primary = merged.get("primary_class_canonical", pd.Series("", index=merged.index)).astype(str).str.upper()
    is_safe = primary.eq("SAFE")
    is_stress = primary.isin(["NEAR", "VIOLATION", "INFEASIBLE"]) | merged.get(
        "stress_training", pd.Series(False, index=merged.index)
    ).fillna(False).astype(bool)
    if sampling_strategy != "mixed_opf_training":
        selected = merged.loc[is_stress | (merged["controllable_ev_kw_sum"] > 0)].copy()
        return _limit_selected(selected, max_scenarios)

    total = int(max_scenarios) if max_scenarios else len(merged)
    total = max(total, 0)
    stress_n = min(int(round(total * float(stress_share))), int(is_stress.sum()))
    high_safe_n = min(int(round(total * float(high_ev_safe_share))), int(is_safe.sum()))
    ordinary_n = max(total - stress_n - high_safe_n, 0)

    stress = merged.loc[is_stress].sort_values(
        ["primary_class_canonical", "controllable_ev_kw_sum"], ascending=[True, False], kind="mergesort"
    )
    safe = merged.loc[is_safe].sort_values("controllable_ev_kw_sum", ascending=False, kind="mergesort")
    high_safe = safe.head(high_safe_n)
    ordinary_safe = safe.iloc[high_safe_n:].head(ordinary_n)
    selected = pd.concat([stress.head(stress_n), high_safe, ordinary_safe], ignore_index=True)
    if selected.empty and not merged.empty:
        selected = merged.head(total if total else len(merged)).copy()
    return _limit_selected(selected.drop_duplicates("scenario_id"), max_scenarios)


def _limit_selected(selected: pd.DataFrame, max_scenarios: int | None) -> pd.DataFrame:
    if max_scenarios is not None and int(max_scenarios) > 0:
        return selected.head(int(max_scenarios)).reset_index(drop=True)
    return selected.reset_index(drop=True)


def compute_per_unit_base(transformer_kva: float | None = None, v_base_kv: float | None = None, s_base_mva: float | None = None) -> PerUnitBase:
    v_base = float(v_base_kv or 0.4)
    s_base = float(s_base_mva or max(1.0, _safe_float(transformer_kva, 0.0) / 1000.0))
    z_base = (v_base**2) / max(s_base, 1e-9)
    i_base = s_base / (math.sqrt(3.0) * max(v_base, 1e-9))
    return PerUnitBase(s_base_mva=s_base, v_base_kv=v_base, z_base_ohm=z_base, i_base_ka=i_base)


def build_radial_model_inputs(
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    *,
    transformer_kva: float | None = None,
    s_base_mva: float | None = None,
    default_v_base_kv: float = 0.4,
    radialization_mode: str = "auto_spanning_tree",
    required_node_ids: set[str] | None = None,
    allow_drop_disconnected_unloaded: bool = True,
) -> dict[str, Any]:
    """Orient a radial LV topology and convert branch data to per unit."""

    required_node = {"electrical_node_id"}
    required_edge = {"electrical_edge_id", "from_node_id", "to_node_id", "length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"}
    missing_node = sorted(required_node - set(area_nodes.columns))
    missing_edge = sorted(required_edge - set(area_edges.columns))
    if missing_node or missing_edge:
        return {
            "applicable": False,
            "reason": f"missing_columns nodes={missing_node} edges={missing_edge}",
            "checks": {"all_r_x_present": False},
        }
    nodes = [str(value) for value in area_nodes["electrical_node_id"].tolist()]
    node_index = {node_id: idx for idx, node_id in enumerate(nodes)}
    root_candidates = area_nodes[
        area_nodes.get("node_type", pd.Series("", index=area_nodes.index)).astype(str).str.contains("transformer", case=False, na=False)
    ]
    root_id = str(root_candidates.iloc[0]["electrical_node_id"]) if not root_candidates.empty else nodes[0]
    root_idx = node_index[root_id]

    adjacency: dict[str, list[dict[str, Any]]] = {node_id: [] for node_id in nodes}
    raw_edges = []
    for _, edge in area_edges.iterrows():
        from_id = str(edge["from_node_id"])
        to_id = str(edge["to_node_id"])
        if from_id not in node_index or to_id not in node_index:
            continue
        edge_rec = edge.to_dict()
        raw_edges.append(edge_rec)
        adjacency[from_id].append({"neighbor": to_id, "edge": edge_rec})
        adjacency[to_id].append({"neighbor": from_id, "edge": edge_rec})
    is_radial_edge_count = len(raw_edges) == max(len(nodes) - 1, 0)
    if not is_radial_edge_count and radialization_mode == "strict":
        return {
            "applicable": False,
            "reason": f"not_radial_edge_count nodes={len(nodes)} edges={len(raw_edges)}",
            "checks": {"is_radial": False, "has_single_source_or_virtual_source": bool(root_id)},
        }

    seen = {root_id}
    queue = [root_id]
    oriented: list[dict[str, Any]] = []
    selected_edge_ids: set[str] = set()
    while queue:
        parent = queue.pop(0)
        for item in adjacency.get(parent, []):
            child = item["neighbor"]
            if child in seen:
                continue
            seen.add(child)
            queue.append(child)
            edge = dict(item["edge"])
            edge["oriented_from_node_id"] = parent
            edge["oriented_to_node_id"] = child
            oriented.append(edge)
            selected_edge_ids.add(str(edge.get("electrical_edge_id")))
    if len(seen) != len(nodes) or len(oriented) != len(raw_edges):
        can_radialize_connected = len(seen) == len(nodes) and len(oriented) == max(len(nodes) - 1, 0)
        required = {str(node_id) for node_id in (required_node_ids or set()) if str(node_id)}
        missing_required = sorted(required - seen)
        can_drop_unloaded = (
            allow_drop_disconnected_unloaded
            and radialization_mode == "auto_spanning_tree"
            and len(seen) < len(nodes)
            and not missing_required
        )
        if can_drop_unloaded:
            filtered_nodes = area_nodes[area_nodes["electrical_node_id"].astype(str).isin(seen)].copy()
            filtered_edges = area_edges[
                area_edges["from_node_id"].astype(str).isin(seen) & area_edges["to_node_id"].astype(str).isin(seen)
            ].copy()
            model = build_radial_model_inputs(
                filtered_nodes,
                filtered_edges,
                transformer_kva=transformer_kva,
                s_base_mva=s_base_mva,
                default_v_base_kv=default_v_base_kv,
                radialization_mode=radialization_mode,
                required_node_ids=required,
                allow_drop_disconnected_unloaded=False,
            )
            model.setdefault("checks", {})
            model["checks"]["dropped_disconnected_unloaded_node_count"] = int(len(nodes) - len(seen))
            model["checks"]["dropped_disconnected_unloaded_edge_count"] = int(len(raw_edges) - len(filtered_edges))
            return model
        if not can_radialize_connected or missing_required:
            return {
                "applicable": False,
                "reason": (
                    f"not_connected_or_cycle nodes_seen={len(seen)} nodes={len(nodes)} "
                    f"oriented_edges={len(oriented)} raw_edges={len(raw_edges)}"
                    + (f" missing_required_nodes={len(missing_required)}" if missing_required else "")
                ),
                "checks": {
                    "is_radial": False,
                    "all_edges_oriented": False,
                    "missing_required_node_count": int(len(missing_required)),
                    "missing_required_node_examples": missing_required[:5],
                },
            }
    if len(oriented) != max(len(nodes) - 1, 0):
        return {
            "applicable": False,
            "reason": f"spanning_tree_failed nodes_seen={len(seen)} nodes={len(nodes)} oriented_edges={len(oriented)} raw_edges={len(raw_edges)}",
            "checks": {"is_radial": False, "all_edges_oriented": False, "radialized_for_socp": False},
        }

    v_base = _safe_float(area_nodes.get("vn_kv", pd.Series([default_v_base_kv])).dropna().iloc[0] if "vn_kv" in area_nodes else default_v_base_kv, default_v_base_kv)
    base = compute_per_unit_base(transformer_kva=transformer_kva, v_base_kv=v_base, s_base_mva=s_base_mva)
    parent_idx: list[int] = []
    child_idx: list[int] = []
    edge_ids: list[str] = []
    r_pu: list[float] = []
    x_pu: list[float] = []
    i_limit_pu_sq: list[float] = []
    bad_limits = 0
    for edge in oriented:
        length_km = max(_safe_float(edge.get("length_km"), _safe_float(edge.get("length_m"), 0.0) / 1000.0), 1e-6)
        r_ohm = max(_safe_float(edge.get("r_ohm_per_km"), np.nan), 0.0) * length_km
        x_ohm = max(_safe_float(edge.get("x_ohm_per_km"), np.nan), 0.0) * length_km
        max_i = _safe_float(edge.get("max_i_ka"), np.nan)
        if not math.isfinite(r_ohm) or not math.isfinite(x_ohm):
            return {"applicable": False, "reason": "missing_or_invalid_r_x", "checks": {"all_r_x_present": False}}
        if not math.isfinite(max_i) or max_i <= 0:
            bad_limits += 1
            max_i = 0.6
        parent_idx.append(node_index[str(edge["oriented_from_node_id"])])
        child_idx.append(node_index[str(edge["oriented_to_node_id"])])
        edge_ids.append(str(edge.get("electrical_edge_id")))
        r_pu.append(r_ohm / max(base.z_base_ohm, 1e-12))
        x_pu.append(x_ohm / max(base.z_base_ohm, 1e-12))
        i_limit_pu_sq.append((max_i / max(base.i_base_ka, 1e-12)) ** 2)
    checks = {
        "is_radial": bool(is_radial_edge_count),
        "has_single_source_or_virtual_source": bool(root_id),
        "all_edges_oriented": True,
        "all_r_x_present": True,
        "all_current_limits_present": bad_limits == 0,
        "all_voltage_bases_known": bool(v_base > 0),
        "transformer_mode_handled": True,
        "radialized_for_socp": bool(not is_radial_edge_count and radialization_mode == "auto_spanning_tree"),
        "ignored_extra_edge_count": int(max(len(raw_edges) - len(oriented), 0)),
        "topology_reduction_mode": "none" if is_radial_edge_count else radialization_mode,
    }
    return {
        "applicable": True,
        "reason": "",
        "checks": checks,
        "node_ids": nodes,
        "node_index": node_index,
        "root_id": root_id,
        "root_idx": root_idx,
        "edge_ids": edge_ids,
        "parent_idx": np.asarray(parent_idx, dtype=int),
        "child_idx": np.asarray(child_idx, dtype=int),
        "r_pu": np.asarray(r_pu, dtype=float),
        "x_pu": np.asarray(x_pu, dtype=float),
        "i_limit_pu_sq": np.asarray(i_limit_pu_sq, dtype=float),
        "base": base,
        "ignored_edge_ids": sorted({str(edge.get("electrical_edge_id")) for edge in raw_edges} - selected_edge_ids),
    }


def build_ev_availability(
    area_nodes: pd.DataFrame,
    scenario_injections: pd.DataFrame,
    node_ids: list[str],
    *,
    expected_steps: int,
    availability_mode: str,
) -> dict[str, Any]:
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    n = len(node_ids)
    t_count = int(expected_steps)
    base_p_kw = np.zeros((n, t_count), dtype=float)
    base_q_kvar = np.zeros((n, t_count), dtype=float)
    ev_orig_kw = np.zeros((n, t_count), dtype=float)
    ev_orig_q_kvar = np.zeros((n, t_count), dtype=float)
    ev_cap_kw = np.zeros((n, t_count), dtype=float)
    active_window = np.zeros((n, t_count), dtype=bool)
    session_parsed = False
    if scenario_injections.empty:
        return {
            "base_p_kw": base_p_kw,
            "base_q_kvar": base_q_kvar,
            "ev_orig_kw": ev_orig_kw,
            "ev_orig_q_kvar": ev_orig_q_kvar,
            "ev_cap_kw": ev_cap_kw,
            "active_window": active_window,
            "availability_model": "no_ev",
            "session_window_enforced": False,
        }
    ev_mask = _is_ev_mask(scenario_injections)
    controllable_mask = _is_controllable_ev_mask(scenario_injections)
    for _, row in scenario_injections.iterrows():
        node_id = str(row.get("electrical_node_id"))
        if node_id not in node_index:
            continue
        ti = _safe_int(row.get("time_index"), -1)
        if ti < 0 or ti >= t_count:
            continue
        p_kw = _safe_float(row.get("p_kw"), 0.0)
        q_kvar = _safe_float(row.get("q_kvar"), 0.0)
        idx = node_index[node_id]
        if bool(ev_mask.loc[row.name]):
            if bool(controllable_mask.loc[row.name]):
                ev_orig_kw[idx, ti] += max(p_kw, 0.0)
                ev_orig_q_kvar[idx, ti] += max(q_kvar, 0.0)
                active_window[idx, ti] = True
                session_text = str(row.get("session_ids_json") or "").strip()
                if session_text not in {"", "[]", "nan", "None"}:
                    session_parsed = True
            else:
                base_p_kw[idx, ti] += p_kw
                base_q_kvar[idx, ti] += q_kvar
        else:
            base_p_kw[idx, ti] += p_kw
            base_q_kvar[idx, ti] += q_kvar
    p_ev_capacity = {
        str(row["electrical_node_id"]): _safe_float(row.get("p_ev_capacity_kw"), 0.0)
        for _, row in area_nodes.iterrows()
        if "electrical_node_id" in row
    }
    for node_id, idx in node_index.items():
        observed_max = float(ev_orig_kw[idx, :].max()) if t_count else 0.0
        node_cap = max(_safe_float(p_ev_capacity.get(node_id), 0.0), observed_max)
        if node_cap <= 0 and observed_max > 0:
            node_cap = observed_max
        if "aggregate_daily" in availability_mode:
            ev_cap_kw[idx, :] = node_cap
        else:
            ev_cap_kw[idx, active_window[idx, :]] = node_cap
    model = "session_aware" if session_parsed and availability_mode.startswith("session_aware") else "terminal_aggregate"
    return {
        "base_p_kw": base_p_kw,
        "base_q_kvar": base_q_kvar,
        "ev_orig_kw": ev_orig_kw,
        "ev_orig_q_kvar": ev_orig_q_kvar,
        "ev_cap_kw": ev_cap_kw,
        "active_window": active_window,
        "availability_model": model,
        "session_window_enforced": bool(model == "session_aware"),
    }


def _solve_cvxpy_problem(cp: Any, objective: Any, constraints: list[Any], solver_timeout_seconds: int) -> tuple[str | None, str, Any]:
    problem = cp.Problem(cp.Minimize(objective), constraints)
    solver_name = None
    termination = "not_solved"
    inaccurate: tuple[str | None, str, Any] | None = None
    for candidate in ("CLARABEL", "SCS"):
        try:
            if candidate == "CLARABEL":
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
                    problem.solve(
                        solver=getattr(cp, candidate),
                        verbose=False,
                        time_limit=float(solver_timeout_seconds),
                        tol_gap_abs=1e-7,
                        tol_gap_rel=1e-7,
                        tol_feas=1e-7,
                        max_iter=2000,
                    )
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
                    problem.solve(
                        solver=getattr(cp, candidate),
                        verbose=False,
                        time_limit_secs=float(solver_timeout_seconds),
                        eps_abs=1e-5,
                        eps_rel=1e-5,
                        max_iters=100000,
                    )
            solver_name = candidate
            termination = str(problem.status)
            if problem.status == cp.OPTIMAL:
                return solver_name, termination, problem
            if problem.status == cp.OPTIMAL_INACCURATE and inaccurate is None:
                inaccurate = (solver_name, termination, problem)
        except Exception:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
                    problem.solve(solver=getattr(cp, candidate), verbose=False)
                solver_name = candidate
                termination = str(problem.status)
                if problem.status == cp.OPTIMAL:
                    return solver_name, termination, problem
                if problem.status == cp.OPTIMAL_INACCURATE and inaccurate is None:
                    inaccurate = (solver_name, termination, problem)
            except Exception as exc:
                solver_name = candidate
                termination = f"{type(exc).__name__}: {exc}"
                continue
    if inaccurate is not None:
        return inaccurate
    return solver_name, termination, problem


def _lexicographic_tolerance(value: Any) -> float:
    base = abs(_safe_float(value, 0.0))
    return max(1e-7, base * 1e-5)


def _optimized_injections_from_node_schedule(
    scenario_injections: pd.DataFrame,
    node_ids: list[str],
    optimized_ev_kw: np.ndarray,
    *,
    expected_steps: int,
) -> pd.DataFrame:
    out = scenario_injections.copy()
    controllable = _is_controllable_ev_mask(out)
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    for (node_id, time_index), group in out.loc[controllable].groupby(["electrical_node_id", "time_index"], sort=False):
        idx = node_index.get(str(node_id))
        ti = _safe_int(time_index, -1)
        if idx is None or ti < 0 or ti >= int(expected_steps):
            continue
        target_kw = max(float(optimized_ev_kw[idx, ti]), 0.0)
        original = pd.to_numeric(group["p_kw"], errors="coerce").fillna(0.0).clip(lower=0.0)
        original_sum = float(original.sum())
        if original_sum <= 1e-9:
            weights = np.full(len(group), 1.0 / max(len(group), 1))
        else:
            weights = original.to_numpy(dtype=float) / original_sum
        p_values = target_kw * weights
        pf = pd.to_numeric(group.get("power_factor", pd.Series(0.97, index=group.index)), errors="coerce").fillna(0.97).clip(0.1, 1.0)
        q_ratio = np.tan(np.arccos(pf.to_numpy(dtype=float)))
        out.loc[group.index, "p_kw"] = p_values
        out.loc[group.index, "q_kvar"] = p_values * q_ratio
    return out


def _post_validate_schedule(
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    optimized_injections: pd.DataFrame,
    *,
    transformer_kva: float,
    scenario_id: str,
    secondary_area_id: str,
    source_vm_pu: float,
    expected_steps: int,
    policy: OpfConstraintPolicy,
    write_post_pf_details: bool,
) -> dict[str, Any]:
    pfs: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    for time_index in range(int(expected_steps)):
        step = optimized_injections[
            pd.to_numeric(optimized_injections["time_index"], errors="coerce").fillna(-1).astype(int).eq(time_index)
        ]
        pf = _pf_with_policy(
            area_nodes,
            area_edges,
            step,
            transformer_kva,
            source_vm_pu=source_vm_pu,
            scenario_id=scenario_id,
            secondary_area_id=secondary_area_id,
            time_index=time_index,
            return_details=write_post_pf_details,
        )
        pfs.append(pf)
        for row in pf.get("pf_node_labels", []) or []:
            node_rows.append(
                {
                    "scenario_id": scenario_id,
                    "secondary_area_id": secondary_area_id,
                    "time_index": time_index,
                    "node_id": row.get("node_id"),
                    "vm_pu": row.get("vm_pu"),
                    "va_degree": row.get("va_degree"),
                    "base_p_kw": row.get("base_p_kw"),
                    "ev_p_kw": row.get("ev_p_kw"),
                    "total_p_kw": row.get("total_p_kw"),
                    "formulation_type": None,
                    "engine_name": None,
                    "opf_ac_ev_contract_version": OPF_AC_EV_CONTRACT_VERSION,
                    "valid_for_regression": None,
                }
            )
        for row in pf.get("pf_edge_labels", []) or []:
            edge_rows.append(
                {
                    "scenario_id": scenario_id,
                    "secondary_area_id": secondary_area_id,
                    "time_index": time_index,
                    "edge_id": row.get("edge_id"),
                    "from_node_id": row.get("from_node_id"),
                    "to_node_id": row.get("to_node_id"),
                    "loading_percent": row.get("loading_percent"),
                    "p_from_kw": row.get("p_from_kw"),
                    "q_from_kvar": row.get("q_from_kvar"),
                    "loss_p_kw": row.get("loss_p_kw"),
                    "formulation_type": None,
                    "engine_name": None,
                    "opf_ac_ev_contract_version": OPF_AC_EV_CONTRACT_VERSION,
                    "valid_for_regression": None,
                }
            )
    converged = [bool(pf.get("converged", False)) for pf in pfs]
    v_min_values = [_safe_float(pf.get("v_min_pu"), np.nan) for pf in pfs if bool(pf.get("converged", False))]
    v_max_values = [_safe_float(pf.get("v_max_pu"), np.nan) for pf in pfs if bool(pf.get("converged", False))]
    line_values = [_safe_float(pf.get("max_line_loading_percent"), np.nan) for pf in pfs if bool(pf.get("converged", False))]
    trafo_values = [_safe_float(pf.get("max_trafo_loading_percent"), np.nan) for pf in pfs if bool(pf.get("converged", False))]
    post = {
        "pfs": pfs,
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "timesteps_post_pf_converged": int(sum(converged)),
        "post_control_v_min_pu": float(np.nanmin(v_min_values)) if v_min_values else np.nan,
        "post_control_v_max_pu": float(np.nanmax(v_max_values)) if v_max_values else np.nan,
        "post_control_max_line_loading_percent": float(np.nanmax(line_values)) if line_values else np.nan,
        "post_control_max_trafo_loading_percent": float(np.nanmax(trafo_values)) if trafo_values else np.nan,
    }
    class_record = canonical_class_record(
        post["post_control_v_min_pu"],
        post["post_control_v_max_pu"],
        post["post_control_max_line_loading_percent"],
        post["post_control_max_trafo_loading_percent"],
        pf_converged=post["timesteps_post_pf_converged"] == int(expected_steps),
    )
    post.update(class_record)
    _, voltage_ok, thermal_ok = _constraints_satisfied(
        {
            "converged": post["timesteps_post_pf_converged"] == int(expected_steps),
            "v_min_pu": post["post_control_v_min_pu"],
            "v_max_pu": post["post_control_v_max_pu"],
            "max_line_loading_percent": post["post_control_max_line_loading_percent"],
            "max_trafo_loading_percent": post["post_control_max_trafo_loading_percent"],
        },
        policy,
    )
    post["voltage_constraints_satisfied"] = voltage_ok
    post["thermal_constraints_satisfied"] = thermal_ok
    post["post_pf_valid"] = bool(voltage_ok and thermal_ok)
    return post


def solve_all48_radial_branch_flow_socp(
    *,
    scenario: pd.Series,
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    scenario_injections: pd.DataFrame,
    transformer_kva: float,
    source_vm_pu: float,
    expected_steps: int,
    time_step_hours: float,
    policy: OpfConstraintPolicy,
    availability_mode: str,
    solver_timeout_seconds: int,
    write_post_pf_details: bool,
    radialization_mode: str = "auto_spanning_tree",
) -> dict[str, Any]:
    scenario_id = str(scenario["scenario_id"])
    area_id = str(scenario["secondary_area_id"])
    scenario_injections, node_alignment_report = align_injection_node_ids(area_nodes, scenario_injections)
    try:
        import cvxpy as cp  # type: ignore
    except Exception as exc:
        return _not_applicable_result(
            scenario,
            "all48_radial_branch_flow_socp",
            "cvxpy_radial_branch_flow_socp",
            f"cvxpy_or_conic_solver_not_available: {type(exc).__name__}: {exc}",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
        )

    radial = build_radial_model_inputs(
        area_nodes,
        area_edges,
        transformer_kva=transformer_kva,
        radialization_mode=radialization_mode,
        required_node_ids=set(scenario_injections.get("electrical_node_id", pd.Series(dtype=str)).astype(str)),
    )
    if not radial.get("applicable"):
        return _not_applicable_result(
            scenario,
            "all48_radial_branch_flow_socp",
            "cvxpy_radial_branch_flow_socp",
            str(radial.get("reason")),
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            diagnostic_detail={"topology_checks": radial.get("checks", {}), "node_alignment": node_alignment_report},
        )

    if not _is_complete_sequence(scenario_injections, expected_steps):
        return _status_result(
            scenario,
            "all48_radial_branch_flow_socp",
            "cvxpy_radial_branch_flow_socp",
            "formulation_not_applicable",
            "missing_required_0_to_47_timestep_sequence",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model="not_checked",
            diagnostic_detail={"node_alignment": node_alignment_report},
        )

    node_ids = radial["node_ids"]
    availability = build_ev_availability(
        area_nodes,
        scenario_injections,
        node_ids,
        expected_steps=expected_steps,
        availability_mode=availability_mode,
    )
    if float(np.sum(availability["ev_orig_kw"])) <= 1e-9:
        return _status_result(
            scenario,
            "all48_radial_branch_flow_socp",
            "cvxpy_radial_branch_flow_socp",
            "no_controllable_ev",
            "no_controllable_ev_energy",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model=availability["availability_model"],
            diagnostic_detail={"node_alignment": node_alignment_report},
        )

    start = time.perf_counter()
    n = len(node_ids)
    e_count = len(radial["edge_ids"])
    t_count = int(expected_steps)
    base = radial["base"]
    s_base = float(base.s_base_mva)
    dt = float(time_step_hours)
    parent_idx = radial["parent_idx"]
    child_idx = radial["child_idx"]
    r_pu = radial["r_pu"]
    x_pu = radial["x_pu"]
    i_limit_pu_sq = radial["i_limit_pu_sq"]
    root_idx = int(radial["root_idx"])

    base_p = availability["base_p_kw"] / 1000.0 / s_base
    base_q = availability["base_q_kvar"] / 1000.0 / s_base
    p_orig = availability["ev_orig_kw"] / 1000.0 / s_base
    ev_cap = availability["ev_cap_kw"] / 1000.0 / s_base
    pf_values = []
    for node_id in node_ids:
        node_rows = scenario_injections[scenario_injections["electrical_node_id"].astype(str).eq(str(node_id))]
        pf = pd.to_numeric(node_rows.get("power_factor", pd.Series(dtype=float)), errors="coerce").dropna()
        pf_values.append(float(pf.clip(0.1, 1.0).median()) if len(pf) else 0.97)
    q_ratio = np.tan(np.arccos(np.asarray(pf_values, dtype=float).clip(0.1, 1.0)))[:, None]
    total_original_ev_pu_h = float(np.sum(p_orig) * dt)
    if total_original_ev_pu_h <= 1e-12:
        total_original_ev_pu_h = 1e-12

    v = cp.Variable((n, t_count), name="v")
    p_ev = cp.Variable((n, t_count), nonneg=True, name="p_ev")
    p_flow = cp.Variable((e_count, t_count), name="p_flow")
    q_flow = cp.Variable((e_count, t_count), name="q_flow")
    ell = cp.Variable((e_count, t_count), nonneg=True, name="ell")
    unserved = cp.Variable(n, nonneg=True, name="unserved_ev_energy")
    v_low_slack = cp.Variable((n, t_count), nonneg=True, name="v_low_slack")
    v_high_slack = cp.Variable((n, t_count), nonneg=True, name="v_high_slack")
    line_slack = cp.Variable((e_count, t_count), nonneg=True, name="line_slack")
    trafo_slack = cp.Variable(t_count, nonneg=True, name="trafo_apparent_power_slack")

    p_load = base_p + p_ev
    q_load = base_q + cp.multiply(q_ratio, p_ev)
    children_by_node: dict[int, list[int]] = {idx: [] for idx in range(n)}
    incoming_by_child: dict[int, int] = {}
    for edge_idx, child in enumerate(child_idx):
        children_by_node[int(parent_idx[edge_idx])].append(edge_idx)
        incoming_by_child[int(child)] = edge_idx

    constraints: list[Any] = [
        p_ev <= ev_cap,
        v[root_idx, :] == float(source_vm_pu) ** 2,
        v >= policy.v_min_hard**2 - v_low_slack,
        v <= policy.v_max_hard**2 + v_high_slack,
        ell <= i_limit_pu_sq[:, None] + line_slack,
        cp.sum(p_ev, axis=1) * dt + unserved == np.sum(p_orig, axis=1) * dt,
    ]
    root_out_edges = children_by_node.get(root_idx, [])
    if root_out_edges:
        root_p = cp.sum(p_flow[root_out_edges, :], axis=0)
        root_q = cp.sum(q_flow[root_out_edges, :], axis=0)
        transformer_mva = max(_safe_float(transformer_kva, 0.0) / 1000.0, 1e-6)
        trafo_limit_pu = max(transformer_mva / max(s_base, 1e-12) * policy.trafo_max_percent / 100.0, 1e-6)
        try:
            constraints.append(
                cp.SOC(
                    trafo_limit_pu + trafo_slack,
                    cp.vstack([root_p, root_q]),
                    axis=0,
                )
            )
        except TypeError:
            for time_index in range(t_count):
                constraints.append(
                    cp.SOC(
                        trafo_limit_pu + trafo_slack[time_index],
                        cp.hstack([root_p[time_index], root_q[time_index]]),
                    )
                )
    else:
        constraints.append(trafo_slack == 0.0)
    for edge_idx in range(e_count):
        parent = int(parent_idx[edge_idx])
        child = int(child_idx[edge_idx])
        out_edges = children_by_node.get(child, [])
        out_p = cp.sum(p_flow[out_edges, :], axis=0) if out_edges else 0.0
        out_q = cp.sum(q_flow[out_edges, :], axis=0) if out_edges else 0.0
        constraints.extend(
            [
                p_flow[edge_idx, :] == p_load[child, :] + out_p + float(r_pu[edge_idx]) * ell[edge_idx, :],
                q_flow[edge_idx, :] == q_load[child, :] + out_q + float(x_pu[edge_idx]) * ell[edge_idx, :],
                v[child, :]
                == v[parent, :]
                - 2.0 * (float(r_pu[edge_idx]) * p_flow[edge_idx, :] + float(x_pu[edge_idx]) * q_flow[edge_idx, :])
                + (float(r_pu[edge_idx]) ** 2 + float(x_pu[edge_idx]) ** 2) * ell[edge_idx, :],
            ]
        )
        try:
            constraints.append(
                cp.SOC(
                    v[parent, :] + ell[edge_idx, :],
                    cp.vstack([2.0 * p_flow[edge_idx, :], 2.0 * q_flow[edge_idx, :], v[parent, :] - ell[edge_idx, :]]),
                    axis=0,
                )
            )
        except TypeError:
            for time_index in range(t_count):
                constraints.append(
                    cp.SOC(
                        v[parent, time_index] + ell[edge_idx, time_index],
                        cp.hstack(
                            [
                                2.0 * p_flow[edge_idx, time_index],
                                2.0 * q_flow[edge_idx, time_index],
                                v[parent, time_index] - ell[edge_idx, time_index],
                            ]
                        ),
                    )
                )

    trafo_slack_norm = cp.sum(trafo_slack) / max(t_count, 1)
    emergency_slack_norm = (
        cp.sum(v_low_slack) + cp.sum(v_high_slack) + cp.sum(line_slack) + trafo_slack_norm
    ) / max(n * t_count + e_count * t_count + t_count, 1)
    unserved_norm = cp.sum(unserved) / total_original_ev_pu_h
    deviation_norm = cp.sum(cp.abs(p_ev - p_orig)) * dt / total_original_ev_pu_h
    smoothness_norm = cp.sum(cp.abs(p_ev[:, 1:] - p_ev[:, :-1])) / max(total_original_ev_pu_h, 1e-12)
    losses_norm = cp.sum(cp.multiply(r_pu[:, None], ell)) * dt / max(total_original_ev_pu_h, 1e-12)
    stage_constraints = list(constraints)
    solver_name, termination, problem = _solve_cvxpy_problem(cp, emergency_slack_norm, stage_constraints, solver_timeout_seconds)
    stage1_status = str(problem.status)
    if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        emergency_value = float(emergency_slack_norm.value)
        stage_constraints = stage_constraints + [emergency_slack_norm <= emergency_value + _lexicographic_tolerance(emergency_value)]
        solver_name, termination, problem = _solve_cvxpy_problem(cp, unserved_norm, stage_constraints, solver_timeout_seconds)
    stage2_status = str(problem.status)
    if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        unserved_value = float(unserved_norm.value)
        stage_constraints = stage_constraints + [unserved_norm <= unserved_value + _lexicographic_tolerance(unserved_value)]
        final_objective = deviation_norm + 0.1 * smoothness_norm + 0.1 * losses_norm
        solver_name, termination, problem = _solve_cvxpy_problem(cp, final_objective, stage_constraints, solver_timeout_seconds)
    stage3_status = str(problem.status)

    runtime = time.perf_counter() - start
    if runtime > float(solver_timeout_seconds):
        status = "solver_timeout"
    elif problem.status not in {"optimal", "optimal_inaccurate"}:
        status = "solver_infeasible" if str(problem.status).lower().startswith("infeasible") else "solver_exception"
    else:
        status = "solved"
    if status != "solved":
        return _status_result(
            scenario,
            "all48_radial_branch_flow_socp",
            "cvxpy_radial_branch_flow_socp",
            status,
            str(termination),
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model=availability["availability_model"],
            runtime_seconds=runtime,
            solver_name=solver_name,
            solver_termination_status=termination,
            diagnostic_detail={
                "stage1_emergency_status": stage1_status,
                "stage2_unserved_status": stage2_status,
                "stage3_quality_status": stage3_status,
                "node_alignment": node_alignment_report,
                "topology_checks": radial.get("checks", {}),
            },
        )

    p_ev_value = np.maximum(np.asarray(p_ev.value, dtype=float), 0.0)
    v_value = np.asarray(v.value, dtype=float)
    ell_value = np.maximum(np.asarray(ell.value, dtype=float), 0.0)
    p_value = np.asarray(p_flow.value, dtype=float)
    q_value = np.asarray(q_flow.value, dtype=float)
    slack = np.maximum(v_value[parent_idx, :] * ell_value - p_value**2 - q_value**2, 0.0)
    socp_max_slack = float(np.nanmax(slack)) if slack.size else 0.0
    socp_mean_slack = float(np.nanmean(slack)) if slack.size else 0.0
    trafo_slack_value = np.maximum(np.asarray(trafo_slack.value, dtype=float), 0.0)
    exactness_status = "tight" if socp_max_slack <= policy.socp_tight_slack_tolerance else "loose"

    optimized_injections = _optimized_injections_from_node_schedule(
        scenario_injections,
        node_ids,
        p_ev_value * s_base * 1000.0,
        expected_steps=expected_steps,
    )
    post = _post_validate_schedule(
        area_nodes,
        area_edges,
        optimized_injections,
        transformer_kva=transformer_kva,
        scenario_id=scenario_id,
        secondary_area_id=area_id,
        source_vm_pu=source_vm_pu,
        expected_steps=expected_steps,
        policy=policy,
        write_post_pf_details=write_post_pf_details,
    )
    if exactness_status == "loose":
        status = "relaxation_failed_validation"
    elif not bool(post["post_pf_valid"]):
        status = "post_pf_infeasible"
    else:
        status = "solved"
    total_optimized_ev_kwh = float(np.sum(p_ev_value) * s_base * 1000.0 * dt)
    total_original_ev_kwh = float(np.sum(availability["ev_orig_kw"]) * dt)
    total_unserved_ev_kwh = float(np.sum(np.maximum(np.asarray(unserved.value, dtype=float), 0.0)) * s_base * 1000.0)
    return _solved_result(
        scenario,
        "all48_radial_branch_flow_socp",
        "cvxpy_radial_branch_flow_socp",
        status,
        expected_steps=expected_steps,
        time_step_hours=time_step_hours,
        availability_mode=availability_mode,
        availability_model=availability["availability_model"],
        session_window_enforced=availability["session_window_enforced"],
        total_original_ev_kwh=total_original_ev_kwh,
        total_optimized_ev_kwh=total_optimized_ev_kwh,
        total_unserved_ev_kwh=total_unserved_ev_kwh,
        optimized_ev_kw=p_ev_value * s_base * 1000.0,
        original_ev_kw=availability["ev_orig_kw"],
        ev_cap_kw=availability["ev_cap_kw"],
        active_window=availability["active_window"],
        node_ids=node_ids,
        post=post,
        runtime_seconds=runtime,
        solver_name=solver_name,
        solver_termination_status=termination,
        socp_max_slack=socp_max_slack,
        socp_mean_slack=socp_mean_slack,
        exactness_status=exactness_status,
        objective_values={
            "objective_total": float(problem.value),
            "objective_method": "lexicographic_normalized_socp",
            "emergency_slack_norm": float(emergency_slack_norm.value),
            "transformer_slack_norm": float(trafo_slack_norm.value),
            "transformer_slack_max_pu": float(np.nanmax(trafo_slack_value)) if trafo_slack_value.size else 0.0,
            "transformer_slack_sum_pu": float(np.nansum(trafo_slack_value)) if trafo_slack_value.size else 0.0,
            "unserved_ev_kwh_norm": float(unserved_norm.value),
            "deviation_kwh_norm": float(deviation_norm.value),
            "smoothness_norm": float(smoothness_norm.value),
            "losses_pu_norm": float(losses_norm.value),
        },
        diagnostic_detail={
            "node_alignment": node_alignment_report,
            "topology_checks": radial.get("checks", {}),
            "transformer_limit_pu": trafo_limit_pu if root_out_edges else None,
        },
    )


def solve_single_step_ac_opf(
    *,
    scenario: pd.Series,
    area_nodes: pd.DataFrame,
    area_edges: pd.DataFrame,
    scenario_injections: pd.DataFrame,
    transformer_kva: float,
    source_vm_pu: float,
    expected_steps: int,
    time_step_hours: float,
    policy: OpfConstraintPolicy,
    availability_mode: str,
    write_post_pf_details: bool,
) -> dict[str, Any]:
    scenario_id = str(scenario["scenario_id"])
    area_id = str(scenario["secondary_area_id"])
    scenario_injections, node_alignment_report = align_injection_node_ids(area_nodes, scenario_injections)
    if scenario_injections.empty:
        return _status_result(
            scenario,
            "single_step_ac_opf",
            "pandapower_single_step_ac_opf",
            "formulation_not_applicable",
            "empty_injection_timeseries",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model="not_checked",
            diagnostic_detail={"node_alignment": node_alignment_report},
        )
    if _is_controllable_ev_mask(scenario_injections).sum() == 0:
        return _status_result(
            scenario,
            "single_step_ac_opf",
            "pandapower_single_step_ac_opf",
            "no_controllable_ev",
            "no_controllable_ev_rows",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model="terminal_aggregate",
            diagnostic_detail={"node_alignment": node_alignment_report},
        )
    selected_time = _safe_int(scenario.get("critical_time_index"), 0)
    selected_time = max(0, min(selected_time, int(expected_steps) - 1))
    step = scenario_injections[pd.to_numeric(scenario_injections["time_index"], errors="coerce").fillna(-1).astype(int).eq(selected_time)].copy()
    start = time.perf_counter()
    try:
        import pandapower as pp

        net, bus_by_node = _build_net(area_nodes, area_edges, source_vm_pu=source_vm_pu)
        ev_load_ids: list[tuple[int, str, float, float]] = []
        for _, row in step.iterrows():
            node_id = str(row.get("electrical_node_id"))
            if node_id not in bus_by_node:
                continue
            p_kw = _safe_float(row.get("p_kw"), 0.0)
            q_kvar = _safe_float(row.get("q_kvar"), 0.0)
            if abs(p_kw) <= 1e-9 and abs(q_kvar) <= 1e-9:
                continue
            is_ctrl_ev = bool(_is_controllable_ev_mask(pd.DataFrame([row])).iloc[0])
            if is_ctrl_ev:
                load_idx = pp.create_load(
                    net,
                    bus=bus_by_node[node_id],
                    p_mw=p_kw / 1000.0,
                    q_mvar=q_kvar / 1000.0,
                    controllable=True,
                    min_p_mw=0.0,
                    max_p_mw=max(p_kw / 1000.0, 0.0),
                    min_q_mvar=0.0,
                    max_q_mvar=max(q_kvar / 1000.0, 0.0),
                    name=f"ctrl_ev::{node_id}",
                )
                try:
                    pp.create_poly_cost(net, load_idx, "load", cp1_eur_per_mw=-1.0)
                except TypeError:
                    pp.create_poly_cost(net, load_idx, "load", cp1_eur_per_mw=-1.0)
                pf = _safe_float(row.get("power_factor"), 0.97)
                q_ratio = math.tan(math.acos(max(min(pf, 1.0), 0.1)))
                ev_load_ids.append((load_idx, node_id, p_kw, q_ratio))
            else:
                pp.create_load(net, bus=bus_by_node[node_id], p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            pp.runopp(net, verbose=False, numba=False)
        optimized = step.copy()
        for load_idx, node_id, _original_kw, q_ratio in ev_load_ids:
            if load_idx not in net.res_load.index:
                continue
            opt_kw = max(float(net.res_load.loc[load_idx, "p_mw"]) * 1000.0, 0.0)
            mask = optimized.index[
                optimized["electrical_node_id"].astype(str).eq(node_id)
                & _is_controllable_ev_mask(optimized)
            ]
            if len(mask) == 0:
                continue
            weights = pd.to_numeric(optimized.loc[mask, "p_kw"], errors="coerce").fillna(0.0).clip(lower=0.0)
            weight_sum = float(weights.sum())
            if weight_sum <= 1e-9:
                weights = pd.Series(np.full(len(mask), 1.0 / max(len(mask), 1)), index=mask)
            else:
                weights = weights / weight_sum
            optimized.loc[mask, "p_kw"] = opt_kw * weights.to_numpy(dtype=float)
            optimized.loc[mask, "q_kvar"] = opt_kw * weights.to_numpy(dtype=float) * q_ratio
        full_schedule = scenario_injections.copy()
        full_schedule.loc[optimized.index, ["p_kw", "q_kvar"]] = optimized[["p_kw", "q_kvar"]]
        post = _post_validate_schedule(
            area_nodes,
            area_edges,
            full_schedule,
            transformer_kva=transformer_kva,
            scenario_id=scenario_id,
            secondary_area_id=area_id,
            source_vm_pu=source_vm_pu,
            expected_steps=expected_steps,
            policy=policy,
            write_post_pf_details=write_post_pf_details,
        )
        original_ev = _total_ev_kwh(scenario_injections, time_step_hours)
        optimized_ev = _total_ev_kwh(full_schedule, time_step_hours)
        status = "solved" if bool(post["post_pf_valid"]) else "post_pf_infeasible"
        return _solved_result(
            scenario,
            "single_step_ac_opf",
            "pandapower_single_step_ac_opf",
            status,
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model="terminal_aggregate",
            session_window_enforced=False,
            total_original_ev_kwh=original_ev,
            total_optimized_ev_kwh=optimized_ev,
            total_unserved_ev_kwh=max(original_ev - optimized_ev, 0.0),
            optimized_ev_kw=None,
            original_ev_kw=None,
            ev_cap_kw=None,
            active_window=None,
            node_ids=[],
            post=post,
            runtime_seconds=time.perf_counter() - start,
            solver_name="pandapower.runopp",
            solver_termination_status=str(getattr(net, "OPF_converged", "")),
            exactness_status="not_applicable",
            objective_values={"objective_method": "pandapower_negative_load_cost"},
            selected_time_index=selected_time,
            diagnostic_detail={"node_alignment": node_alignment_report},
        )
    except Exception as exc:
        return _status_result(
            scenario,
            "single_step_ac_opf",
            "pandapower_single_step_ac_opf",
            "solver_exception",
            f"{type(exc).__name__}: {str(exc)[:300]}",
            expected_steps=expected_steps,
            time_step_hours=time_step_hours,
            availability_mode=availability_mode,
            availability_model="terminal_aggregate",
            runtime_seconds=time.perf_counter() - start,
            solver_name="pandapower.runopp",
            solver_termination_status="exception",
            diagnostic_detail={"node_alignment": node_alignment_report},
        )


def _not_applicable_result(
    scenario: pd.Series,
    formulation_type: str,
    engine_name: str,
    reason: str,
    *,
    expected_steps: int,
    time_step_hours: float,
    availability_mode: str,
    diagnostic_detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _status_result(
        scenario,
        formulation_type,
        engine_name,
        "formulation_not_applicable",
        reason,
        expected_steps=expected_steps,
        time_step_hours=time_step_hours,
        availability_mode=availability_mode,
        availability_model="not_checked",
        diagnostic_detail=diagnostic_detail,
    )


def _status_result(
    scenario: pd.Series,
    formulation_type: str,
    engine_name: str,
    solver_status_detail: str,
    invalid_reason: str,
    *,
    expected_steps: int,
    time_step_hours: float,
    availability_mode: str,
    availability_model: str,
    runtime_seconds: float = 0.0,
    solver_name: str | None = None,
    solver_termination_status: str | None = None,
    diagnostic_detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    common = base_label_record(
        scenario_id=str(scenario["scenario_id"]),
        secondary_area_id=str(scenario["secondary_area_id"]),
        scenario_family=_scenario_family(scenario),
        source_root_id=str(scenario.get("source_root_id")) if scenario.get("source_root_id") is not None else None,
        source_zip_hf_path=str(scenario.get("source_zip_hf_path")) if scenario.get("source_zip_hf_path") is not None else None,
        formulation_type=formulation_type,
        engine_name=engine_name,
        solver_status_detail=solver_status_detail,
        invalid_reason=invalid_reason,
        availability_mode_requested=availability_mode,
        availability_model=availability_model,
        expected_steps=expected_steps,
        time_step_hours=time_step_hours,
        timesteps_attempted=0,
        timesteps_solved=0,
        timesteps_post_pf_converged=0,
        opf_relaxation_exactness_status="not_applicable",
        valid_for_regression=False,
        valid_for_status_classification=True,
        valid_for_policy_training=False,
    )
    return _frames_from_records(
        common,
        schedule_extra={
            "graph_id": f"{scenario['scenario_id']}__opf_ac_ev",
            "selected_time_index": None,
            "total_original_ev_kwh": 0.0,
            "total_optimized_ev_kwh": 0.0,
            "total_served_ev_kwh": 0.0,
            "total_unserved_ev_kwh": 0.0,
            "energy_conservation_error_kwh": 0.0,
        },
        solver_extra={
            "runtime_seconds": runtime_seconds,
            "solver_name": solver_name,
            "solver_termination_status": solver_termination_status,
            "solver_iterations": None,
            "pf_runs_used": 0,
            "failure_count_at_write": None,
            "batch_id": None,
            "resume_skipped": False,
            "diagnostic_detail": json.dumps(diagnostic_detail or {}, default=str),
        },
    )


def _solved_result(
    scenario: pd.Series,
    formulation_type: str,
    engine_name: str,
    solver_status_detail: str,
    *,
    expected_steps: int,
    time_step_hours: float,
    availability_mode: str,
    availability_model: str,
    session_window_enforced: bool,
    total_original_ev_kwh: float,
    total_optimized_ev_kwh: float,
    total_unserved_ev_kwh: float,
    optimized_ev_kw: np.ndarray | None,
    original_ev_kw: np.ndarray | None,
    ev_cap_kw: np.ndarray | None,
    active_window: np.ndarray | None,
    node_ids: list[str],
    post: dict[str, Any],
    runtime_seconds: float,
    solver_name: str | None,
    solver_termination_status: str | None,
    exactness_status: str = "not_checked",
    socp_max_slack: float | None = None,
    socp_mean_slack: float | None = None,
    objective_values: dict[str, Any] | None = None,
    selected_time_index: int | None = None,
    diagnostic_detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    is_valid = bool(solver_status_detail == "solved" and post.get("post_pf_valid"))
    common = base_label_record(
        scenario_id=str(scenario["scenario_id"]),
        secondary_area_id=str(scenario["secondary_area_id"]),
        scenario_family=_scenario_family(scenario),
        source_root_id=str(scenario.get("source_root_id")) if scenario.get("source_root_id") is not None else None,
        source_zip_hf_path=str(scenario.get("source_zip_hf_path")) if scenario.get("source_zip_hf_path") is not None else None,
        formulation_type=formulation_type,
        engine_name=engine_name,
        solver_status_detail=solver_status_detail,
        invalid_reason="" if is_valid else solver_status_detail,
        availability_mode_requested=availability_mode,
        availability_model=availability_model,
        expected_steps=expected_steps,
        time_step_hours=time_step_hours,
        timesteps_attempted=expected_steps,
        timesteps_solved=expected_steps if solver_status_detail in {"solved", "post_pf_infeasible", "relaxation_failed_validation"} else 0,
        timesteps_post_pf_converged=int(post.get("timesteps_post_pf_converged", 0)),
        socp_max_slack=socp_max_slack,
        socp_mean_slack=socp_mean_slack,
        post_pf_voltage_max_abs_error=0.0,
        post_pf_loading_max_abs_error=0.0,
        post_pf_validation_gap=0.0 if is_valid else 1.0,
        opf_relaxation_exactness_status=exactness_status if exactness_status in EXACTNESS_STATUS else "not_checked",
        valid_for_regression=is_valid,
        valid_for_status_classification=True,
        valid_for_policy_training=is_valid,
    )
    pre_class = {
        "primary_class_canonical": scenario.get("primary_class_canonical"),
        "primary_subclass": scenario.get("primary_subclass"),
        "v_min_pu": _finite_or_none(scenario.get("v_min_pu")),
        "v_max_pu": None,
        "max_line_loading_percent": _finite_or_none(scenario.get("max_line_loading_percent")),
        "max_trafo_loading_percent": _finite_or_none(scenario.get("max_trafo_loading_percent")),
    }
    energy_error = abs(float(total_original_ev_kwh) - float(total_optimized_ev_kwh) - float(total_unserved_ev_kwh))
    schedule_extra = {
        "graph_id": f"{scenario['scenario_id']}__opf_ac_ev",
        "selected_time_index": selected_time_index,
        "total_original_ev_kwh": float(total_original_ev_kwh),
        "total_optimized_ev_kwh": float(total_optimized_ev_kwh),
        "total_served_ev_kwh": float(total_optimized_ev_kwh),
        "total_unserved_ev_kwh": float(total_unserved_ev_kwh),
        "energy_conservation_error_kwh": float(energy_error),
        "pre_control_primary_class_canonical": pre_class["primary_class_canonical"],
        "post_control_primary_class_canonical": post.get("primary_class_canonical"),
        "pre_control_primary_subclass": pre_class["primary_subclass"],
        "post_control_primary_subclass": post.get("primary_subclass"),
        "pre_control_v_min_pu": pre_class["v_min_pu"],
        "pre_control_v_max_pu": pre_class["v_max_pu"],
        "pre_control_max_line_loading_percent": pre_class["max_line_loading_percent"],
        "pre_control_max_trafo_loading_percent": pre_class["max_trafo_loading_percent"],
        "post_control_v_min_pu": post.get("post_control_v_min_pu"),
        "post_control_v_max_pu": post.get("post_control_v_max_pu"),
        "post_control_max_line_loading_percent": post.get("post_control_max_line_loading_percent"),
        "post_control_max_trafo_loading_percent": post.get("post_control_max_trafo_loading_percent"),
    }
    solver_extra = {
        "runtime_seconds": runtime_seconds,
        "solver_name": solver_name,
        "solver_termination_status": solver_termination_status,
        "solver_iterations": None,
        "pf_runs_used": int(post.get("timesteps_post_pf_converged", 0)),
        "failure_count_at_write": None,
        "batch_id": None,
        "resume_skipped": False,
        "diagnostic_detail": json.dumps(
            {"class_policy_version": CLASS_POLICY_VERSION, **(diagnostic_detail or {})},
            default=str,
        ),
    }
    frames = _frames_from_records(common, schedule_extra=schedule_extra, solver_extra=solver_extra, objective_extra=objective_values or {})
    terminal_rows: list[dict[str, Any]] = []
    if optimized_ev_kw is not None and original_ev_kw is not None and ev_cap_kw is not None and active_window is not None:
        for node_idx, node_id in enumerate(node_ids):
            if float(np.sum(original_ev_kw[node_idx, :]) + np.sum(optimized_ev_kw[node_idx, :])) <= 1e-9:
                continue
            for time_index in range(optimized_ev_kw.shape[1]):
                if not bool(active_window[node_idx, time_index]) and optimized_ev_kw[node_idx, time_index] <= 1e-9:
                    continue
                served = float(optimized_ev_kw[node_idx, time_index] * time_step_hours)
                original = float(original_ev_kw[node_idx, time_index])
                terminal_rows.append(
                    {
                        **common,
                        "controllable_terminal_id": node_id,
                        "time_index": int(time_index),
                        "original_ev_p_kw": original,
                        "optimized_ev_p_kw": float(optimized_ev_kw[node_idx, time_index]),
                        "optimized_ev_q_kvar": float(optimized_ev_kw[node_idx, time_index] * math.tan(math.acos(0.97))),
                        "ev_cap_kw": float(ev_cap_kw[node_idx, time_index]),
                        "served_energy_kwh": served,
                        "unserved_energy_kwh": max(original * time_step_hours - served, 0.0),
                        "availability_window_active": bool(active_window[node_idx, time_index]),
                        "session_window_enforced": bool(session_window_enforced),
                        "charger_power_satisfied": bool(optimized_ev_kw[node_idx, time_index] <= ev_cap_kw[node_idx, time_index] + 1e-6),
                        "energy_conservation_satisfied": bool(energy_error <= 1e-3),
                    }
                )
    frames["opf_ac_terminal_labels.parquet"] = pd.DataFrame(terminal_rows)
    constraint_rows = []
    for pf in post.get("pfs", []) or []:
        time_index = _safe_int(pf.get("time_index"), len(constraint_rows))
        _, voltage_ok, thermal_ok = _constraints_satisfied(pf, OpfConstraintPolicy())
        constraint_rows.append(
            {
                **common,
                "time_index": time_index,
                "post_control_pf_converged": bool(pf.get("converged", False)),
                "post_control_primary_class_canonical": pf.get("primary_class_canonical"),
                "post_control_primary_subclass": pf.get("primary_subclass"),
                "post_control_v_min_pu": pf.get("v_min_pu"),
                "post_control_v_max_pu": pf.get("v_max_pu"),
                "post_control_max_line_loading_percent": pf.get("max_line_loading_percent"),
                "post_control_max_trafo_loading_percent": pf.get("max_trafo_loading_percent"),
                "voltage_constraints_satisfied": voltage_ok,
                "thermal_constraints_satisfied": thermal_ok,
                "line_constraints_satisfied": bool(_safe_float(pf.get("max_line_loading_percent"), 0.0) <= OpfConstraintPolicy().line_max_percent),
                "trafo_constraints_satisfied": bool(_safe_float(pf.get("max_trafo_loading_percent"), 0.0) <= OpfConstraintPolicy().trafo_max_percent),
                "socp_max_step_slack": socp_max_slack,
                "post_pf_step_validation_gap": 0.0 if voltage_ok and thermal_ok else 1.0,
            }
        )
    frames["opf_ac_constraint_labels.parquet"] = pd.DataFrame(constraint_rows)
    node_rows = pd.DataFrame(post.get("node_rows", []) or [])
    edge_rows = pd.DataFrame(post.get("edge_rows", []) or [])
    for frame in (node_rows, edge_rows):
        if not frame.empty:
            frame["formulation_type"] = formulation_type
            frame["engine_name"] = engine_name
            frame["valid_for_regression"] = is_valid
    frames["opf_ac_post_pf_node_labels.parquet"] = node_rows
    frames["opf_ac_post_pf_edge_labels.parquet"] = edge_rows
    return _ensure_contract_frames(frames)


def _frames_from_records(
    common: dict[str, Any],
    *,
    schedule_extra: dict[str, Any],
    solver_extra: dict[str, Any],
    objective_extra: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    objective_extra = objective_extra or {}
    schedule = pd.DataFrame([{**common, **schedule_extra}])
    solver = pd.DataFrame([{**common, **solver_extra}])
    objective = pd.DataFrame(
        [
            {
                **common,
                "objective_total": objective_extra.get("objective_total"),
                "objective_method": objective_extra.get("objective_method"),
                "emergency_slack_norm": objective_extra.get("emergency_slack_norm"),
                "transformer_slack_norm": objective_extra.get("transformer_slack_norm"),
                "transformer_slack_max_pu": objective_extra.get("transformer_slack_max_pu"),
                "transformer_slack_sum_pu": objective_extra.get("transformer_slack_sum_pu"),
                "unserved_ev_kwh_norm": objective_extra.get("unserved_ev_kwh_norm"),
                "deviation_kwh_norm": objective_extra.get("deviation_kwh_norm"),
                "smoothness_norm": objective_extra.get("smoothness_norm"),
                "losses_pu_norm": objective_extra.get("losses_pu_norm"),
                "total_loss_kw": objective_extra.get("total_loss_kw"),
            }
        ]
    )
    return _ensure_contract_frames(
        {
            "opf_ac_schedule_labels.parquet": schedule,
            "opf_ac_terminal_labels.parquet": empty_frame("opf_ac_terminal_labels.parquet"),
            "opf_ac_constraint_labels.parquet": empty_frame("opf_ac_constraint_labels.parquet"),
            "opf_ac_objective_labels.parquet": objective,
            "opf_ac_solver_status.parquet": solver,
            "opf_ac_post_pf_node_labels.parquet": empty_frame("opf_ac_post_pf_node_labels.parquet"),
            "opf_ac_post_pf_edge_labels.parquet": empty_frame("opf_ac_post_pf_edge_labels.parquet"),
        }
    )


def _ensure_contract_frames(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    required = required_columns_by_file()
    out: dict[str, pd.DataFrame] = {}
    for file_name, columns in required.items():
        if not file_name.endswith(".parquet"):
            continue
        frame = frames.get(file_name, pd.DataFrame()).copy()
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        out[file_name] = frame[list(columns)]
    return out


def _write_scenario_partials(output_root: Path, scenario_id: str, frames: dict[str, pd.DataFrame]) -> None:
    safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(scenario_id))[-180:]
    partial_dir = Path(output_root) / "_partials" / safe_id
    partial_dir.mkdir(parents=True, exist_ok=True)
    for file_name, frame in _ensure_contract_frames(frames).items():
        frame.to_parquet(partial_dir / file_name, index=False)


def _merge_partials(output_root: Path) -> None:
    output_root = Path(output_root)
    partial_root = output_root / "_partials"
    required = required_columns_by_file()
    for file_name, columns in required.items():
        if not file_name.endswith(".parquet"):
            continue
        parts = sorted(partial_root.glob(f"*/{file_name}"))
        frames = [pd.read_parquet(path) for path in parts if path.exists()]
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(columns))
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        if "scenario_id" in frame.columns:
            subset = [column for column in ["scenario_id", "time_index", "controllable_terminal_id", "node_id", "edge_id"] if column in frame.columns]
            if subset:
                frame = frame.drop_duplicates(subset=subset, keep="last")
        frame[list(columns)].to_parquet(output_root / file_name, index=False)


def run_opf_ac_ev_labels(
    topology_root: Path,
    scenario_root: Path,
    pf_label_root: Path,
    output_root: Path | None = None,
    *,
    engine: str = "all48_radial_branch_flow_socp",
    sampling_strategy: str = "mixed_opf_training",
    stress_share: float = 0.70,
    high_ev_safe_share: float = 0.20,
    ordinary_safe_share: float = 0.10,
    source_vm_pu: float = 1.02,
    expected_steps: int = 48,
    time_step_hours: float = 0.5,
    max_scenarios: int | None = None,
    solver_timeout_seconds: int = 900,
    max_runtime_per_scenario: int = 1200,
    max_failures_before_abort: int = 20,
    resume_if_output_exists: bool = True,
    batch_size_scenarios: int = 10,
    availability_mode: str = "session_aware_then_terminal_aggregate",
    v_max_hard: float = 1.05,
    write_post_pf_details: bool = True,
    radialization_mode: str = "auto_spanning_tree",
    skip_known_bad_areas: bool = False,
    skip_area_ids: list[str] | tuple[str, ...] | None = None,
    only_area_ids: list[str] | tuple[str, ...] | None = None,
    scenario_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    if engine not in {"single_step_ac_opf", "all48_radial_branch_flow_socp", "validate_only"}:
        raise ValueError(f"Unsupported engine={engine!r}")
    output_root = Path(output_root or (Path(pf_label_root) / OPF_AC_EV_DIR))
    output_root.mkdir(parents=True, exist_ok=True)
    failed_path = output_root / "failed_scenarios.csv"
    completed_path = output_root / "completed_scenarios.json"
    if not failed_path.exists():
        empty_frame("failed_scenarios.csv").to_csv(failed_path, index=False)
    if not completed_path.exists():
        _write_completed(completed_path, set())

    if engine == "validate_only":
        _merge_partials(output_root)
        validation = validate_opf_ac_ev_contract(output_root, write_report_files=True)
        return validation

    inputs = _read_inputs(Path(topology_root), Path(scenario_root), Path(pf_label_root))
    manifest = inputs["manifest"].copy()
    manifest["source_root_id"] = _root_id(Path(scenario_root))
    policy = OpfConstraintPolicy(v_max_hard=float(v_max_hard))
    has_area_filter = bool(skip_known_bad_areas or skip_area_ids or only_area_ids)
    selection_cap = int(max_scenarios) * 3 if max_scenarios and has_area_filter else max_scenarios
    scenario_id_list = [str(item) for item in (scenario_ids or []) if str(item).strip()]
    scenario_id_order = {scenario_id: idx for idx, scenario_id in enumerate(dict.fromkeys(scenario_id_list))}
    scenario_id_filter = set(scenario_id_order)
    if scenario_id_filter:
        selected = manifest[manifest["scenario_id"].astype(str).isin(scenario_id_filter)].copy()
        selected["_assigned_order"] = selected["scenario_id"].astype(str).map(
            scenario_id_order
        )
        selected = selected.sort_values("_assigned_order", kind="mergesort").drop(columns=["_assigned_order"])
    else:
        selected = select_scenarios(
            manifest,
            inputs["labels"],
            inputs["injections"],
            sampling_strategy=sampling_strategy,
            stress_share=stress_share,
            high_ev_safe_share=high_ev_safe_share,
            ordinary_safe_share=ordinary_safe_share,
            max_scenarios=selection_cap,
        )
    selected, selection_manifest = filter_scenarios_for_opf_eligibility(
        selected,
        skip_known_bad_areas=skip_known_bad_areas,
        skip_area_ids=skip_area_ids,
        only_area_ids=only_area_ids,
    )
    selected = _limit_selected(selected, max_scenarios)
    selection_manifest.to_csv(output_root / "opf_ac_ev_selection_manifest.csv", index=False)
    if scenario_id_filter:
        assigned_present = set(selected["scenario_id"].astype(str)) if "scenario_id" in selected.columns else set()
        missing_assigned = sorted(scenario_id_filter - assigned_present)
        pd.DataFrame({"scenario_id": missing_assigned}).to_csv(
            output_root / "opf_ac_ev_assigned_scenarios_missing_from_root.csv",
            index=False,
        )
    completed = _load_completed(completed_path) if resume_if_output_exists else set()
    selected_scenario_ids = selected["scenario_id"].astype(str) if "scenario_id" in selected.columns else pd.Series(dtype=str)
    total_to_process = int((~selected_scenario_ids.isin(completed)).sum())
    progress_start = time.perf_counter()
    eta_progress_path = output_root / "opf_ac_ev_progress_eta.jsonl"
    eta_tracker = _LoopEtaTracker(
        total=total_to_process,
        historical_seconds=_load_solver_eta_seed(output_root, engine),
    )
    _append_jsonl(
        eta_progress_path,
        {
            "event": "run_start",
            "engine": engine,
            "requested_scenario_count": int(len(selected)),
            "total_to_process": int(total_to_process),
            "resume_if_output_exists": bool(resume_if_output_exists),
            "historical_seconds_per_scenario": eta_tracker.historical_seconds,
            "initial_eta_seconds": eta_tracker.eta_seconds(),
        },
    )
    nodes_by_area = {str(area_id): group.copy() for area_id, group in inputs["nodes"].groupby("secondary_area_id", sort=False)}
    edges_by_area = {str(area_id): group.copy() for area_id, group in inputs["edges"].groupby("secondary_area_id", sort=False)}
    injections_by_scenario = {
        str(scenario_id): group.copy()
        for scenario_id, group in inputs["injections"].groupby("scenario_id", sort=False)
    }
    candidates_by_area = inputs["candidates"].set_index("secondary_area_id").to_dict("index")
    failure_count = 0
    processed = 0
    for row_idx, scenario in selected.iterrows():
        scenario_id = str(scenario["scenario_id"])
        area_id = str(scenario["secondary_area_id"])
        if scenario_id in completed:
            continue
        scenario_start = time.perf_counter()
        try:
            area_nodes = nodes_by_area.get(area_id, pd.DataFrame())
            area_edges = edges_by_area.get(area_id, pd.DataFrame())
            scenario_injections = injections_by_scenario.get(scenario_id, pd.DataFrame())
            transformer_kva = _safe_float(candidates_by_area.get(area_id, {}).get("onan_kva_total"), 630.0)
            if engine == "single_step_ac_opf":
                frames = solve_single_step_ac_opf(
                    scenario=scenario,
                    area_nodes=area_nodes,
                    area_edges=area_edges,
                    scenario_injections=scenario_injections,
                    transformer_kva=transformer_kva,
                    source_vm_pu=source_vm_pu,
                    expected_steps=expected_steps,
                    time_step_hours=time_step_hours,
                    policy=policy,
                    availability_mode=availability_mode,
                    write_post_pf_details=write_post_pf_details,
                )
            else:
                frames = solve_all48_radial_branch_flow_socp(
                    scenario=scenario,
                    area_nodes=area_nodes,
                    area_edges=area_edges,
                    scenario_injections=scenario_injections,
                    transformer_kva=transformer_kva,
                    source_vm_pu=source_vm_pu,
                    expected_steps=expected_steps,
                    time_step_hours=time_step_hours,
                    policy=policy,
                    availability_mode=availability_mode,
                    solver_timeout_seconds=solver_timeout_seconds,
                    write_post_pf_details=write_post_pf_details,
                    radialization_mode=radialization_mode,
                )
            elapsed = time.perf_counter() - scenario_start
            if elapsed > float(max_runtime_per_scenario):
                failure_count += 1
                _append_failure(
                    failed_path,
                    {
                        "scenario_id": scenario_id,
                        "secondary_area_id": area_id,
                        "scenario_family": _scenario_family(scenario),
                        "solver_status_detail": "solver_timeout",
                        "invalid_reason": f"scenario_runtime_seconds={elapsed:.3f}",
                        "failed_at_utc": now_utc(),
                        "attempted_engine": engine,
                    },
                )
            _write_scenario_partials(output_root, scenario_id, frames)
            completed.add(scenario_id)
            _write_completed(completed_path, completed)
            processed += 1
            if processed % max(int(batch_size_scenarios), 1) == 0:
                _merge_partials(output_root)
                validate_opf_ac_ev_contract(output_root, write_report_files=True)
            progress_elapsed = time.perf_counter() - progress_start
            eta_snapshot = eta_tracker.update(elapsed)
            avg_seconds = eta_snapshot["avg_seconds"]
            weighted_seconds = eta_snapshot["weighted_avg_seconds"]
            eta_seconds = eta_snapshot["eta_seconds"]
            total_estimate = eta_snapshot["estimated_total_seconds"]
            overall_completed = len(completed)
            _append_jsonl(
                eta_progress_path,
                {
                    "event": "scenario_complete",
                    "engine": engine,
                    "scenario_id": scenario_id,
                    "secondary_area_id": area_id,
                    "processed": int(processed),
                    "total_to_process": int(total_to_process),
                    "overall_completed": int(overall_completed),
                    "selected_count": int(len(selected)),
                    **eta_snapshot,
                },
            )
            print(
                "OPF AC EV "
                f"{engine}: run {processed}/{total_to_process} complete "
                f"(overall {overall_completed}/{len(selected)}), "
                f"last={_format_duration(elapsed)}, "
                f"avg={avg_seconds:.1f}s/scenario, "
                f"weighted={weighted_seconds:.1f}s/scenario, "
                f"elapsed={_format_duration(progress_elapsed)}, "
                f"eta={_format_duration(eta_seconds)}, "
                f"est_total={_format_duration(total_estimate)}",
                flush=True,
            )
        except Exception as exc:
            failure_count += 1
            _append_failure(
                failed_path,
                {
                    "scenario_id": scenario_id,
                    "secondary_area_id": area_id,
                    "scenario_family": _scenario_family(scenario),
                    "solver_status_detail": "solver_exception",
                    "invalid_reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "failed_at_utc": now_utc(),
                    "attempted_engine": engine,
                },
            )
            if failure_count >= int(max_failures_before_abort):
                break
    _merge_partials(output_root)
    validation = validate_opf_ac_ev_contract(output_root, write_report_files=True)
    summary = summarize_contract(output_root)
    eta_summary = {
        "generated_at_utc": now_utc(),
        "engine": engine,
        "processed_this_run": int(processed),
        "total_to_process": int(total_to_process),
        "elapsed_seconds": float(time.perf_counter() - progress_start),
        "avg_seconds_per_scenario": float(np.mean(eta_tracker.durations)) if eta_tracker.durations else None,
        "weighted_avg_seconds_per_scenario": eta_tracker.weighted_avg_seconds(),
        "progress_path": str(eta_progress_path),
    }
    write_json(output_root / "opf_ac_ev_progress_eta_summary.json", eta_summary)
    summary.update(
        {
            "artifact": "pylovo_backbone_uprn_simbench_opf_ac_ev_labels",
            "engine": engine,
            "requested_scenario_count": int(len(selected)),
            "processed_this_run": int(processed),
            "completed_scenario_count": int(len(_load_completed(completed_path))),
            "failure_count_this_run": int(failure_count),
            "runtime_seconds": float(time.perf_counter() - start),
            "eta_summary": eta_summary,
            "validation_pass": bool(validation.get("pass")),
            "claim_language": (
                "The project uses pandapower AC OPF for single-step AC optimization evidence and a radial "
                "branch-flow SOCP relaxation for scalable all48 EV scheduling, with all accepted labels "
                "validated by nonlinear AC PF."
            ),
        }
    )
    write_report(output_root, summary, validation_report=validation)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-root", type=Path)
    parser.add_argument("--scenario-root", type=Path)
    parser.add_argument("--pf-label-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--implementation-root", type=Path, default=None)
    parser.add_argument("--snapshot-id", type=str, default=None)
    parser.add_argument("--engine", choices=["single_step_ac_opf", "all48_radial_branch_flow_socp", "validate_only"], default="all48_radial_branch_flow_socp")
    parser.add_argument("--sampling-strategy", default="mixed_opf_training")
    parser.add_argument("--stress-share", type=float, default=0.70)
    parser.add_argument("--high-ev-safe-share", type=float, default=0.20)
    parser.add_argument("--ordinary-safe-share", type=float, default=0.10)
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--expected-steps", type=int, default=48)
    parser.add_argument("--time-step-hours", type=float, default=0.5)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--solver-timeout-seconds", type=int, default=900)
    parser.add_argument("--max-runtime-per-scenario", type=int, default=1200)
    parser.add_argument("--max-failures-before-abort", type=int, default=20)
    parser.add_argument("--resume-if-output-exists", type=_str_to_bool, default=True)
    parser.add_argument("--batch-size-scenarios", type=int, default=10)
    parser.add_argument("--availability-mode", default="session_aware_then_terminal_aggregate")
    parser.add_argument("--v-max-hard", type=float, default=1.05)
    parser.add_argument("--write-post-pf-details", type=_str_to_bool, default=True)
    parser.add_argument("--radialization-mode", choices=["strict", "auto_spanning_tree"], default="auto_spanning_tree")
    parser.add_argument("--skip-known-bad-areas", type=_str_to_bool, default=False)
    parser.add_argument("--skip-area-id", action="append", default=[])
    parser.add_argument("--only-area-id", action="append", default=[])
    parser.add_argument("--scenario-id", action="append", default=[])
    parser.add_argument("--scenario-ids-file", type=Path, default=None)
    return parser.parse_args(argv)


def _resolve_roots(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.topology_root and args.scenario_root and args.pf_label_root:
        return Path(args.topology_root), Path(args.scenario_root), Path(args.pf_label_root)
    if not args.implementation_root or not args.snapshot_id:
        raise ValueError("Pass either all explicit roots or --implementation-root with --snapshot-id.")
    implementation_root = Path(args.implementation_root)
    snapshot = f"snapshot={args.snapshot_id}"
    return (
        implementation_root / "topology" / "phase3_9" / snapshot,
        implementation_root / "scenario_factory" / snapshot,
        implementation_root / "solver" / snapshot,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topology_root, scenario_root, pf_label_root = _resolve_roots(args)
    scenario_ids = list(args.scenario_id or [])
    if args.scenario_ids_file:
        frame = pd.read_csv(args.scenario_ids_file)
        if "scenario_id" not in frame.columns:
            raise ValueError(f"scenario ids file must contain scenario_id column: {args.scenario_ids_file}")
        scenario_ids.extend(frame["scenario_id"].dropna().astype(str).tolist())
    result = run_opf_ac_ev_labels(
        topology_root,
        scenario_root,
        pf_label_root,
        args.output_root,
        engine=args.engine,
        sampling_strategy=args.sampling_strategy,
        stress_share=args.stress_share,
        high_ev_safe_share=args.high_ev_safe_share,
        ordinary_safe_share=args.ordinary_safe_share,
        source_vm_pu=args.source_vm_pu,
        expected_steps=args.expected_steps,
        time_step_hours=args.time_step_hours,
        max_scenarios=args.max_scenarios,
        solver_timeout_seconds=args.solver_timeout_seconds,
        max_runtime_per_scenario=args.max_runtime_per_scenario,
        max_failures_before_abort=args.max_failures_before_abort,
        resume_if_output_exists=args.resume_if_output_exists,
        batch_size_scenarios=args.batch_size_scenarios,
        availability_mode=args.availability_mode,
        v_max_hard=args.v_max_hard,
        write_post_pf_details=args.write_post_pf_details,
        radialization_mode=args.radialization_mode,
        skip_known_bad_areas=args.skip_known_bad_areas,
        skip_area_ids=args.skip_area_id,
        only_area_ids=args.only_area_id,
        scenario_ids=scenario_ids,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
