from __future__ import annotations

from .feature_builder import FeatureBundle
from .reason_codes import HIGH_UNCERTAINTY, SEVERE_OOD
from .schemas import HORIZON_STEPS, GateDecision, ProposalRequest
from .snapshot_store import GridSnapshot
from .surrogate_adapters import SurrogatePrediction


class UQGate:
    def evaluate(self, prediction: SurrogatePrediction) -> GateDecision:
        calibration = dict(prediction.diagnostics.get("calibration") or {})
        voltage_q = float(calibration.get("voltage_q") or prediction.uncertainty_width)
        loading_q = float(calibration.get("loading_q") or prediction.uncertainty_width * 100.0)
        v_min_values = [value for value in prediction.predictions.v_min_pu if value is not None]
        edge_values = [value for value in prediction.predictions.worst_edge_loading_percent if value is not None]
        trafo_values = [value for value in prediction.predictions.worst_trafo_loading_percent if value is not None]
        if any(len(values) != HORIZON_STEPS for values in (v_min_values, edge_values, trafo_values)):
            return GateDecision(
                name="uq",
                status="fail",
                reason_codes=[HIGH_UNCERTAINTY, "unavailable_prediction"],
                score=prediction.uncertainty_width,
                details={"method": calibration.get("method") or "unavailable_prediction"},
            )
        min_voltage_lower = min(v_min_values) - voltage_q
        max_loading_upper = max(max(edge_values), max(trafo_values)) + loading_q
        near_voltage_limit = min_voltage_lower < 0.955
        near_loading_limit = max(
            max(edge_values),
            max(trafo_values),
        ) + loading_q > 88.0
        details = {
            "method": calibration.get("method") or "width_fallback",
            "voltage_quantile": voltage_q,
            "loading_quantile": loading_q,
            "min_voltage_lower_bound": round(min_voltage_lower, 6),
            "max_loading_upper_bound": round(max_loading_upper, 6),
        }
        if prediction.uncertainty_width >= 0.075:
            return GateDecision(
                name="uq",
                status="fail",
                reason_codes=[HIGH_UNCERTAINTY],
                score=prediction.uncertainty_width,
                details=details,
            )
        if prediction.uncertainty_width >= 0.05 or near_voltage_limit or near_loading_limit:
            return GateDecision(
                name="uq",
                status="warn",
                reason_codes=[HIGH_UNCERTAINTY],
                score=prediction.uncertainty_width,
                details=details,
            )
        return GateDecision(name="uq", status="pass", reason_codes=[], score=prediction.uncertainty_width, details=details)


class OODGate:
    def evaluate(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> GateDecision:
        support = snapshot.training_support or {}
        supported_areas = set(support.get("area_ids") or [])
        max_supported_ev = float(support.get("max_ev_kw") or 0.0)
        peak_ev = max(step.ev_kw for step in proposal.submitted_schedule)
        reasons: list[str] = []
        status = "pass"
        if not supported_areas or max_supported_ev <= 0:
            reasons.extend([SEVERE_OOD, "missing_training_support"])
            status = "fail"
        if supported_areas and proposal.area_id not in supported_areas:
            reasons.append(SEVERE_OOD)
            status = "fail"
        if max_supported_ev and peak_ev > max_supported_ev * 1.25:
            reasons.append(SEVERE_OOD)
            status = "fail"
        elif max_supported_ev and peak_ev > max_supported_ev:
            reasons.append("ev_kw_above_training_support")
            status = "warn"
        if bundle.feature_schema_hash == "":
            reasons.extend([SEVERE_OOD, "missing_feature_schema_hash"])
            status = "fail"
        reasons = list(dict.fromkeys(reasons))
        return GateDecision(
            name="ood",
            status=status,
            reason_codes=reasons,
            score=peak_ev,
            details={
                "peak_ev_kw": peak_ev,
                "max_supported_ev_kw": max_supported_ev,
                "supported_area_count": len(supported_areas),
                "feature_schema_hash": bundle.feature_schema_hash,
            },
        )
