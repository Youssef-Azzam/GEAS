"""Local DigitalTwin grid advisory service.

This V1 service is deliberately conservative and deterministic. It can replay
pre-exported advisory rows, otherwise it returns mock verdicts labeled
``mock_local_v1`` for local EV-side integration testing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts import (
    ConstraintEnvelopeRequest,
    ConstraintEnvelopeResponse,
    GridAdvisoryResponse,
    GridScheduleProposal,
)
from .impact_evaluator import DigitalTwinImpactEvaluator


class GridAdvisoryService:
    """Evaluate EV charging proposals against replay or deterministic mock logic."""

    def __init__(
        self,
        replay_dir: str | Path | None = None,
        engine_label_dir: str | Path | None = None,
    ) -> None:
        self.replay_dir = Path(replay_dir).resolve() if replay_dir else None
        self.engine_label_dir = Path(engine_label_dir).resolve() if engine_label_dir else self.replay_dir
        self.impact_evaluator = DigitalTwinImpactEvaluator(self.engine_label_dir)
        self._replay_frame = None

    def health(self) -> dict[str, Any]:
        replay_available = self._replay_path() is not None
        label_path = self.impact_evaluator.available_label_path()
        return {
            "status": "ok",
            "service": "digitaltwin_grid_advisory",
            "model_version": "recorded_grid_advisory" if replay_available else "mock_local_v1",
            "replay_available": replay_available,
            "engine_label_available": label_path is not None,
            "engine_label_path": None if label_path is None else str(label_path),
            "supported_evaluation_modes": ["replay", "mock", "surrogate", "ac_pf", "opf", "hybrid"],
        }

    def model_card(self) -> dict[str, Any]:
        card_path = self.replay_dir / "model_card.json" if self.replay_dir else None
        if card_path is not None and card_path.exists():
            return json.loads(card_path.read_text(encoding="utf-8"))
        return {
            "model_version": "mock_local_v1",
            "source": "deterministic local integration mock",
            "intended_use": "EV-side RL/API smoke tests only",
            "supported_evaluation_modes": ["replay", "mock", "surrogate", "ac_pf", "opf", "hybrid"],
            "limitations": [
                "Not a production PF/OPF oracle.",
                "ac_pf/opf/surrogate/hybrid modes use precomputed label tables when configured; otherwise they return a clearly labeled adapter proxy.",
                "Dundee-to-grid mappings are integration/demo mappings unless replaced by a validated topology crosswalk.",
            ],
        }

    def evaluate(self, proposal: GridScheduleProposal) -> GridAdvisoryResponse:
        mode = str(proposal.evaluation_mode or "replay").strip().lower()
        if mode == "mock":
            return self._mock_response(proposal)
        if mode == "hybrid":
            replay_response = self._lookup_replay(proposal)
            if replay_response is not None and replay_response.advisory_available and not replay_response.uq_flag:
                return replay_response.model_copy(
                    update={
                        "evaluation_mode_used": "hybrid",
                        "reason_codes": [*replay_response.reason_codes, "hybrid_replay_hit"],
                    }
                )
            return self.impact_evaluator.evaluate(proposal, mode="hybrid")
        if mode in {"surrogate", "ac_pf", "opf"}:
            return self.impact_evaluator.evaluate(proposal, mode=mode)
        replay_response = self._lookup_replay(proposal)
        if replay_response is not None:
            return replay_response
        return self._mock_response(proposal)

    def batch_evaluate(self, proposals: list[GridScheduleProposal]) -> list[GridAdvisoryResponse]:
        return [self.evaluate(proposal) for proposal in proposals]

    def envelope(self, request: ConstraintEnvelopeRequest) -> ConstraintEnvelopeResponse:
        bucket = _stable_bucket(f"{request.area_id}|{request.station_id or ''}|envelope")
        max_allowed_kw = round(22.0 + (bucket * 128.0), 3)
        return ConstraintEnvelopeResponse(
            area_id=request.area_id,
            station_id=request.station_id,
            timebase_minutes=request.timebase_minutes,
            max_allowed_kw=max_allowed_kw,
            model_version=self.health()["model_version"],
            reason_codes=["local_envelope_from_replay_or_mock"],
        )

    def _mock_response(self, proposal: GridScheduleProposal) -> GridAdvisoryResponse:
        schedule_kw = max((point.p_kw for point in proposal.ev_schedule), default=proposal.charger_kw)
        power_component = min(max(schedule_kw, proposal.charger_kw) / 160.0, 0.55)
        energy_component = min(proposal.requested_energy_kwh / 120.0, 0.25)
        duration_component = min(proposal.duration_steps / 16.0, 0.15)
        bucket = _stable_bucket(
            f"{proposal.area_id}|{proposal.station_id}|{proposal.start_timestamp.isoformat()}|{proposal.request_id}"
        )
        stress_score = round(min(0.12 + power_component + energy_component + duration_component + (bucket * 0.18), 1.0), 4)
        baseline_v_min_pu = round(max(0.99 - (bucket * 0.025), 0.955), 4)
        v_min_pu = round(max(baseline_v_min_pu - (stress_score * 0.06), 0.90), 4)
        baseline_line_loading = round(28.0 + (bucket * 28.0), 3)
        baseline_trafo_loading = round(25.0 + (bucket * 32.0), 3)
        max_line_loading = round(baseline_line_loading + (stress_score * 62.0), 3)
        max_trafo_loading = round(baseline_trafo_loading + (stress_score * 70.0), 3)
        max_allowed_kw = round(max(proposal.charger_kw * (1.0 - max(stress_score - 0.55, 0.0)), 3.7), 3)
        curtailment_required_kw = round(max(proposal.charger_kw - max_allowed_kw, 0.0), 3)
        feasible_energy_kwh = round(
            min(proposal.requested_energy_kwh, max_allowed_kw * proposal.duration_steps * proposal.timebase_minutes / 60.0),
            6,
        )
        voltage_violations = int(v_min_pu < 0.94)
        line_overloads = int(max_line_loading > 100.0)
        trafo_overloads = int(max_trafo_loading > 100.0)

        if v_min_pu < 0.94 or max_line_loading > 100.0 or max_trafo_loading > 100.0:
            verdict = "REJECT"
            risk_class = "VIOLATION"
            reasons = ["mock_voltage_or_loading_violation"]
        elif stress_score >= 0.68:
            verdict = "CAUTIOUS"
            risk_class = "NEAR"
            reasons = ["mock_near_grid_limit"]
        else:
            verdict = "OK"
            risk_class = "SAFE"
            reasons = ["mock_grid_margin_ok"]

        bottleneck_values = {
            "bus": (v_min_pu - 0.94) * 100.0,
            "line": 100.0 - max_line_loading,
            "transformer": 100.0 - max_trafo_loading,
        }
        bottleneck_type = min(bottleneck_values, key=bottleneck_values.get)
        bottleneck_margin = round(float(bottleneck_values[bottleneck_type]), 3)
        bottleneck_id = {
            "bus": proposal.node_id or proposal.demand_point_id or proposal.station_id,
            "line": f"{proposal.area_id}:line_limit",
            "transformer": f"{proposal.area_id}:transformer_limit",
        }[bottleneck_type]
        evaluation_mode = proposal.evaluation_mode if proposal.evaluation_mode in {"surrogate", "ac_pf", "opf", "hybrid"} else "mock"
        opf_feasible = bool(verdict != "REJECT" and feasible_energy_kwh >= proposal.requested_energy_kwh * 0.75)

        return GridAdvisoryResponse(
            verdict=verdict,
            risk_class=risk_class,
            v_min_pu=v_min_pu,
            max_line_loading_percent=max_line_loading,
            max_trafo_loading_percent=max_trafo_loading,
            stress_score=stress_score,
            baseline_v_min_pu=baseline_v_min_pu,
            post_v_min_pu=v_min_pu,
            delta_v_min_pu=round(v_min_pu - baseline_v_min_pu, 6),
            baseline_max_line_loading_percent=baseline_line_loading,
            post_max_line_loading_percent=max_line_loading,
            delta_max_line_loading_percent=round(max_line_loading - baseline_line_loading, 6),
            baseline_max_trafo_loading_percent=baseline_trafo_loading,
            post_max_trafo_loading_percent=max_trafo_loading,
            delta_max_trafo_loading_percent=round(max_trafo_loading - baseline_trafo_loading, 6),
            voltage_violation_count=voltage_violations,
            line_overload_count=line_overloads,
            trafo_overload_count=trafo_overloads,
            bottleneck_element_id=bottleneck_id,
            bottleneck_element_type=bottleneck_type,
            bottleneck_margin_percent=bottleneck_margin,
            max_allowed_kw=max_allowed_kw,
            curtailment_required_kw=curtailment_required_kw,
            feasible_energy_kwh=feasible_energy_kwh,
            opf_feasible=opf_feasible,
            opf_objective_value=round(stress_score * 1000.0 + curtailment_required_kw * 25.0, 6),
            opf_curtailment_kwh=round(max(proposal.requested_energy_kwh - feasible_energy_kwh, 0.0), 6),
            opf_cost_delta=round(stress_score * 5.0 + curtailment_required_kw * 0.15, 6),
            losses_kw=round(1.0 + stress_score * 9.0, 6),
            delta_losses_kw=round(stress_score * 4.0, 6),
            voltage_sensitivity_pu_per_kw=round((v_min_pu - baseline_v_min_pu) / max(schedule_kw, 1.0), 8),
            loading_sensitivity_percent_per_kw=round(
                max(max_line_loading - baseline_line_loading, max_trafo_loading - baseline_trafo_loading) / max(schedule_kw, 1.0),
                8,
            ),
            ood_flag=False,
            uq_flag=False,
            confidence_score=0.82 if proposal.evaluation_mode in {"ac_pf", "opf", "hybrid"} else 0.68,
            reason_codes=reasons,
            model_version="mock_local_v1",
            evaluation_mode_used=evaluation_mode,
            advisory_available=True,
        )

    def _lookup_replay(self, proposal: GridScheduleProposal) -> GridAdvisoryResponse | None:
        frame = self._load_replay_frame()
        if frame is None or frame.empty:
            return None
        matches = frame[frame["station_id"].astype(str) == proposal.station_id]
        if "request_id" in matches.columns:
            exact = matches[matches["request_id"].astype(str) == proposal.request_id]
            if not exact.empty:
                return _row_to_response(exact.iloc[0])
        if "start_timestamp" in matches.columns:
            prefix = proposal.start_timestamp.isoformat()[:16]
            exact_time = matches[matches["start_timestamp"].astype(str).str.startswith(prefix)]
            if not exact_time.empty:
                return _row_to_response(_stable_select(exact_time, proposal))
        if not matches.empty:
            return _row_to_response(_stable_select(matches, proposal))
        return None

    def _load_replay_frame(self):
        if self._replay_frame is not None:
            return self._replay_frame
        replay_path = self._replay_path()
        if replay_path is None:
            self._replay_frame = None
            return None
        import pandas as pd

        if replay_path.suffix == ".parquet":
            self._replay_frame = pd.read_parquet(replay_path)
        else:
            self._replay_frame = pd.read_csv(replay_path)
        return self._replay_frame

    def _replay_path(self) -> Path | None:
        if self.replay_dir is None:
            return None
        for stem in ("feeder_grid_advisory_replay", "rl_candidate_advisory"):
            parquet_path = self.replay_dir / f"{stem}.parquet"
            csv_path = self.replay_dir / f"{stem}.csv"
            if parquet_path.exists():
                return parquet_path
            if csv_path.exists():
                return csv_path
        return None


def _row_to_response(row: Any) -> GridAdvisoryResponse:
    payload: dict[str, Any] = {}
    for field in GridAdvisoryResponse.model_fields:
        if field in row and row[field] == row[field]:
            payload[field] = row[field]
    if isinstance(payload.get("reason_codes"), str):
        payload["reason_codes"] = _parse_reason_codes(payload["reason_codes"])
    payload.setdefault("model_version", "recorded_grid_advisory")
    payload.setdefault("advisory_available", True)
    return GridAdvisoryResponse.model_validate(payload)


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


def _stable_bucket(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _stable_select(frame: Any, proposal: GridScheduleProposal) -> Any:
    if len(frame) <= 1:
        return frame.iloc[0]
    seed_text = "|".join(
        [
            proposal.station_id,
            proposal.request_id,
            str(proposal.episode_id or ""),
            proposal.start_timestamp.isoformat(),
        ]
    )
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    return frame.iloc[int(digest[:12], 16) % len(frame)]


__all__ = ["GridAdvisoryService"]
