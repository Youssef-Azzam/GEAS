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
