"""PF/OPF-ready grid-impact adapter for EV charging proposals.

The production DigitalTwin PF/OPF engines currently live behind scenario and
solver scripts. This adapter gives the advisory API a stable request/response
surface today, can read precomputed PF/OPF label tables when they are supplied,
and otherwise returns a clearly labeled physics proxy instead of pretending a
full solver has run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts import GridAdvisoryResponse, GridScheduleProposal


class DigitalTwinImpactEvaluator:
    """Evaluate rich grid impact for AC-PF/OPF/surrogate advisory modes."""

    def __init__(self, label_dir: str | Path | None = None) -> None:
        self.label_dir = Path(label_dir).resolve() if label_dir else None
        self._label_frame = None

    def available_label_path(self) -> Path | None:
        return self._label_path()

    def evaluate(self, proposal: GridScheduleProposal, *, mode: str) -> GridAdvisoryResponse:
        normalized_mode = _normalize_engine_mode(mode)
        if not proposal.node_id or not proposal.demand_point_id:
            return _unavailable_response(
                proposal,
                mode=normalized_mode,
                reason_codes=["missing_node_or_demand_point_for_grid_engine"],
            )

        row = self._lookup_label(proposal)
        if row is not None:
            return _row_to_response(row, proposal=proposal, mode=normalized_mode)
        return _proxy_response(proposal, mode=normalized_mode)

    def _lookup_label(self, proposal: GridScheduleProposal) -> Any | None:
        frame = self._load_label_frame()
        if frame is None or frame.empty:
            return None

        matches = frame
        strict_columns = {"station_id", "node_id", "demand_point_id"}
        for column, value in (
            ("station_id", proposal.station_id),
            ("node_id", proposal.node_id),
            ("demand_point_id", proposal.demand_point_id),
            ("secondary_area_id", proposal.secondary_area_id or proposal.area_id),
            ("area_id", proposal.area_id),
        ):
            if column in matches.columns and value:
                narrowed = matches[matches[column].astype(str) == str(value)]
                if not narrowed.empty:
                    matches = narrowed
                elif column in strict_columns:
                    return None
        if "request_id" in matches.columns:
            exact = matches[matches["request_id"].astype(str) == proposal.request_id]
            if not exact.empty:
                return exact.iloc[0]
        if "start_timestamp" in matches.columns:
            prefix = proposal.start_timestamp.isoformat()[:16]
            exact_time = matches[matches["start_timestamp"].astype(str).str.startswith(prefix)]
            if not exact_time.empty:
                return exact_time.iloc[0]
        if not matches.empty:
            return matches.iloc[0]
        return None

    def _load_label_frame(self):
        if self._label_frame is not None:
            return self._label_frame
        path = self._label_path()
        if path is None:
            self._label_frame = None
            return None
        import pandas as pd

        self._label_frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        return self._label_frame

    def _label_path(self) -> Path | None:
        if self.label_dir is None:
            return None
        stems = (
            "feeder_pf_opf_candidate_labels",
            "pf_opf_candidate_labels",
            "feeder_grid_advisory_replay",
            "opf_proxy_control_labels",
        )
        for stem in stems:
            parquet_path = self.label_dir / f"{stem}.parquet"
            csv_path = self.label_dir / f"{stem}.csv"
            if parquet_path.exists():
                return parquet_path
            if csv_path.exists():
                return csv_path
        return None


def _row_to_response(row: Any, *, proposal: GridScheduleProposal, mode: str) -> GridAdvisoryResponse:
    payload: dict[str, Any] = {}
    for field in GridAdvisoryResponse.model_fields:
        if field in row and row[field] == row[field]:
            payload[field] = row[field]

    if isinstance(payload.get("reason_codes"), str):
        payload["reason_codes"] = _parse_reason_codes(payload["reason_codes"])

    payload.setdefault("post_v_min_pu", _row_float(row, ["post_v_min_pu", "v_min_pu"], 1.0))
    payload.setdefault("baseline_v_min_pu", _row_float(row, ["baseline_v_min_pu"], payload["post_v_min_pu"]))
    payload.setdefault("delta_v_min_pu", payload["post_v_min_pu"] - payload["baseline_v_min_pu"])
    payload.setdefault(
        "post_max_line_loading_percent",
        _row_float(row, ["post_max_line_loading_percent", "max_line_loading_percent"], 0.0),
    )
    payload.setdefault(
        "baseline_max_line_loading_percent",
        _row_float(row, ["baseline_max_line_loading_percent"], max(payload["post_max_line_loading_percent"] - 5.0, 0.0)),
    )
    payload.setdefault(
        "delta_max_line_loading_percent",
        payload["post_max_line_loading_percent"] - payload["baseline_max_line_loading_percent"],
    )
    payload.setdefault(
        "post_max_trafo_loading_percent",
        _row_float(row, ["post_max_trafo_loading_percent", "max_trafo_loading_percent"], 0.0),
    )
    payload.setdefault(
        "baseline_max_trafo_loading_percent",
        _row_float(row, ["baseline_max_trafo_loading_percent"], max(payload["post_max_trafo_loading_percent"] - 5.0, 0.0)),
    )
    payload.setdefault(
        "delta_max_trafo_loading_percent",
        payload["post_max_trafo_loading_percent"] - payload["baseline_max_trafo_loading_percent"],
    )
    payload.setdefault("v_min_pu", payload["post_v_min_pu"])
    payload.setdefault("max_line_loading_percent", payload["post_max_line_loading_percent"])
    payload.setdefault("max_trafo_loading_percent", payload["post_max_trafo_loading_percent"])
    payload.setdefault("stress_score", _stress_from_payload(payload))
    payload.setdefault("verdict", _verdict(payload))
    payload.setdefault("risk_class", _risk_class(payload))
    payload.setdefault("max_allowed_kw", _max_allowed_kw(proposal, payload["stress_score"]))
    payload.setdefault("curtailment_required_kw", max(proposal.charger_kw - payload["max_allowed_kw"], 0.0))
    payload.setdefault(
        "feasible_energy_kwh",
        min(proposal.requested_energy_kwh, payload["max_allowed_kw"] * proposal.duration_steps * proposal.timebase_minutes / 60.0),
    )
    payload.setdefault("opf_feasible", payload["verdict"] != "REJECT")
    payload.setdefault("reason_codes", ["pf_opf_label_table_match"])
    payload.setdefault("model_version", f"digitaltwin_{mode}_label_table_v1")
    payload.setdefault("evaluation_mode_used", mode)
    payload.setdefault("advisory_available", True)
    payload.setdefault("physical_truth_level", "opf_proxy" if mode == "opf" else "area_pf")
    payload.setdefault("label_source_kind", "area_reuse")
    payload.setdefault("candidate_replay_confidence", 0.72 if mode == "opf" else 0.68)
    return GridAdvisoryResponse.model_validate(payload)


def _proxy_response(proposal: GridScheduleProposal, *, mode: str) -> GridAdvisoryResponse:
    schedule_kw = max((point.p_kw for point in proposal.ev_schedule), default=proposal.charger_kw)
    bucket = _stable_bucket(
        f"{proposal.area_id}|{proposal.node_id}|{proposal.demand_point_id}|{proposal.start_timestamp.isoformat()}"
    )
    capacity_scale = max(proposal.charger_kw, schedule_kw, 1.0)
    stress_score = round(
        min(
            0.08
            + min(capacity_scale / 180.0, 0.58)
            + min(proposal.requested_energy_kwh / 140.0, 0.26)
            + min(proposal.duration_steps / 24.0, 0.12)
            + bucket * 0.14,
            1.0,
        ),
        4,
    )
    baseline_v_min_pu = round(max(0.992 - bucket * 0.035, 0.948), 5)
    post_v_min_pu = round(max(baseline_v_min_pu - stress_score * 0.055, 0.90), 5)
    baseline_line_loading = round(24.0 + bucket * 36.0, 4)
    baseline_trafo_loading = round(22.0 + bucket * 40.0, 4)
    post_line_loading = round(baseline_line_loading + stress_score * 66.0, 4)
    post_trafo_loading = round(baseline_trafo_loading + stress_score * 72.0, 4)
    max_allowed_kw = _max_allowed_kw(
        proposal,
        stress_score,
        voltage_margin=max(post_v_min_pu - 0.94, 0.0),
        loading_margin=max(100.0 - max(post_line_loading, post_trafo_loading), 0.0),
    )
    curtailment_kw = round(max(proposal.charger_kw - max_allowed_kw, 0.0), 6)
    feasible_energy = round(
        min(proposal.requested_energy_kwh, max_allowed_kw * proposal.duration_steps * proposal.timebase_minutes / 60.0),
        6,
    )
    voltage_violations = int(post_v_min_pu < 0.94)
    line_overloads = int(post_line_loading > 100.0)
    trafo_overloads = int(post_trafo_loading > 100.0)
    payload = {
        "post_v_min_pu": post_v_min_pu,
        "post_max_line_loading_percent": post_line_loading,
        "post_max_trafo_loading_percent": post_trafo_loading,
        "voltage_violation_count": voltage_violations,
        "line_overload_count": line_overloads,
        "trafo_overload_count": trafo_overloads,
    }
    verdict = _verdict(payload)
    risk_class = _risk_class(payload)
    bottleneck_values = {
        "bus": (post_v_min_pu - 0.94) * 100.0,
        "line": 100.0 - post_line_loading,
        "transformer": 100.0 - post_trafo_loading,
    }
    bottleneck_type = min(bottleneck_values, key=bottleneck_values.get)
    opf_feasible = bool(verdict != "REJECT" and feasible_energy >= proposal.requested_energy_kwh * 0.8)
    if mode == "opf" and curtailment_kw > 0.0:
        opf_feasible = feasible_energy >= proposal.requested_energy_kwh * 0.6

    return GridAdvisoryResponse(
        verdict=verdict,
        risk_class=risk_class,
        v_min_pu=post_v_min_pu,
        max_line_loading_percent=post_line_loading,
        max_trafo_loading_percent=post_trafo_loading,
        stress_score=stress_score,
        baseline_v_min_pu=baseline_v_min_pu,
        post_v_min_pu=post_v_min_pu,
        delta_v_min_pu=round(post_v_min_pu - baseline_v_min_pu, 8),
        baseline_max_line_loading_percent=baseline_line_loading,
        post_max_line_loading_percent=post_line_loading,
        delta_max_line_loading_percent=round(post_line_loading - baseline_line_loading, 8),
        baseline_max_trafo_loading_percent=baseline_trafo_loading,
        post_max_trafo_loading_percent=post_trafo_loading,
        delta_max_trafo_loading_percent=round(post_trafo_loading - baseline_trafo_loading, 8),
        voltage_violation_count=voltage_violations,
        line_overload_count=line_overloads,
        trafo_overload_count=trafo_overloads,
        bottleneck_element_id=_bottleneck_id(proposal, bottleneck_type),
        bottleneck_element_type=bottleneck_type,
        bottleneck_margin_percent=round(float(bottleneck_values[bottleneck_type]), 6),
        max_allowed_kw=max_allowed_kw,
        curtailment_required_kw=curtailment_kw,
        feasible_energy_kwh=feasible_energy,
        opf_feasible=opf_feasible,
        opf_objective_value=round(stress_score * 1200.0 + curtailment_kw * 35.0, 6),
        opf_curtailment_kwh=round(max(proposal.requested_energy_kwh - feasible_energy, 0.0), 6),
        opf_cost_delta=round(stress_score * 7.0 + curtailment_kw * 0.22, 6),
        losses_kw=round(0.8 + stress_score * 8.5, 6),
        delta_losses_kw=round(stress_score * max(schedule_kw, 1.0) * 0.018, 6),
        voltage_sensitivity_pu_per_kw=round((post_v_min_pu - baseline_v_min_pu) / max(schedule_kw, 1.0), 10),
        loading_sensitivity_percent_per_kw=round(
            max(post_line_loading - baseline_line_loading, post_trafo_loading - baseline_trafo_loading)
            / max(schedule_kw, 1.0),
            10,
        ),
        ood_flag=False,
        uq_flag=True,
        confidence_score=0.58 if mode in {"ac_pf", "opf"} else 0.52,
        reason_codes=[
            f"{mode}_backend_adapter_proxy",
            "pf_opf_label_table_not_configured_or_no_match",
            "not_full_solver_execution",
        ],
        model_version=f"digitaltwin_{mode}_adapter_proxy_v1",
        evaluation_mode_used=mode,
        advisory_available=True,
        physical_truth_level="adapter_proxy",
        label_source_kind="adapter_proxy",
        candidate_replay_confidence=0.35,
    )


def _unavailable_response(
    proposal: GridScheduleProposal,
    *,
    mode: str,
    reason_codes: list[str],
) -> GridAdvisoryResponse:
    return GridAdvisoryResponse(
        verdict="REJECT",
        risk_class="VIOLATION",
        stress_score=1.0,
        max_allowed_kw=0.0,
        curtailment_required_kw=proposal.charger_kw,
        feasible_energy_kwh=0.0,
        opf_feasible=False,
        opf_curtailment_kwh=proposal.requested_energy_kwh,
        bottleneck_element_id=proposal.node_id or proposal.demand_point_id or proposal.station_id,
        bottleneck_element_type="bus",
        bottleneck_margin_percent=-100.0,
        ood_flag=True,
        uq_flag=True,
        confidence_score=0.0,
        reason_codes=reason_codes,
        model_version=f"digitaltwin_{mode}_unavailable_v1",
        evaluation_mode_used=mode,
        advisory_available=False,
        physical_truth_level="unknown",
        label_source_kind="unavailable",
        candidate_replay_confidence=0.0,
    )


def _max_allowed_kw(
    proposal: GridScheduleProposal,
    stress_score: float,
    *,
    voltage_margin: float | None = None,
    loading_margin: float | None = None,
) -> float:
    stress_factor = max(1.0 - max(stress_score - 0.52, 0.0) * 1.35, 0.12)
    margin_factor = 1.0
    if voltage_margin is not None:
        margin_factor = min(margin_factor, max(voltage_margin / 0.04, 0.08))
    if loading_margin is not None:
        margin_factor = min(margin_factor, max(loading_margin / 30.0, 0.08))
    return round(max(proposal.charger_kw * stress_factor * margin_factor, 0.0), 6)


def _stress_from_payload(payload: dict[str, Any]) -> float:
    voltage_component = max((0.97 - float(payload.get("post_v_min_pu", 1.0))) / 0.08, 0.0)
    line_component = max((float(payload.get("post_max_line_loading_percent", 0.0)) - 70.0) / 45.0, 0.0)
    trafo_component = max((float(payload.get("post_max_trafo_loading_percent", 0.0)) - 70.0) / 45.0, 0.0)
    violation_component = (
        float(payload.get("voltage_violation_count", 0.0))
        + float(payload.get("line_overload_count", 0.0))
        + float(payload.get("trafo_overload_count", 0.0))
    ) * 0.25
    return round(min(max(voltage_component, line_component, trafo_component) + violation_component, 1.0), 6)


def _verdict(payload: dict[str, Any]) -> str:
    if (
        float(payload.get("post_v_min_pu", 1.0)) < 0.94
        or float(payload.get("post_max_line_loading_percent", 0.0)) > 100.0
        or float(payload.get("post_max_trafo_loading_percent", 0.0)) > 100.0
        or int(payload.get("voltage_violation_count", 0) or 0) > 0
        or int(payload.get("line_overload_count", 0) or 0) > 0
        or int(payload.get("trafo_overload_count", 0) or 0) > 0
    ):
        return "REJECT"
    if (
        float(payload.get("post_v_min_pu", 1.0)) < 0.955
        or float(payload.get("post_max_line_loading_percent", 0.0)) > 85.0
        or float(payload.get("post_max_trafo_loading_percent", 0.0)) > 85.0
        or float(payload.get("stress_score", 0.0)) >= 0.68
    ):
        return "CAUTIOUS"
    return "OK"


def _risk_class(payload: dict[str, Any]) -> str:
    verdict = _verdict(payload)
    if verdict == "REJECT":
        return "VIOLATION"
    if verdict == "CAUTIOUS":
        return "NEAR"
    return "SAFE"


def _bottleneck_id(proposal: GridScheduleProposal, bottleneck_type: str) -> str:
    if bottleneck_type == "bus":
        return proposal.node_id or proposal.demand_point_id or proposal.station_id
    if bottleneck_type == "line":
        return f"{proposal.area_id}:line_limit"
    return f"{proposal.area_id}:transformer_limit"


def _row_float(row: Any, names: list[str], default: float) -> float:
    for name in names:
        if name in row and row[name] == row[name]:
            try:
                return float(row[name])
            except (TypeError, ValueError):
                continue
    return float(default)


def _parse_reason_codes(value: str) -> list[str]:
    stripped = value.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return [part.strip() for part in stripped.split(";") if part.strip()]
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return [str(parsed)]


def _normalize_engine_mode(mode: str) -> str:
    normalized = str(mode or "ac_pf").strip().lower()
    return normalized if normalized in {"surrogate", "ac_pf", "opf", "hybrid"} else "ac_pf"


def _stable_bucket(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


__all__ = ["DigitalTwinImpactEvaluator"]
