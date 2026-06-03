from __future__ import annotations

import math

from .reason_codes import PREDICTED_THERMAL_VIOLATION, PREDICTED_VOLTAGE_VIOLATION
from .schemas import HORIZON_STEPS, GateDecision, PredictionSeries


class PhysicsGate:
    def evaluate(self, predictions: PredictionSeries) -> GateDecision:
        reasons: list[str] = []
        voltage_lower_limit = 0.94
        voltage_upper_limit = 1.06
        thermal_limit_percent = 100.0
        v_min_values = [value for value in predictions.v_min_pu if value is not None]
        v_max_values = [value for value in predictions.v_max_pu if value is not None]
        edge_values = [value for value in predictions.worst_edge_loading_percent if value is not None]
        trafo_values = [value for value in predictions.worst_trafo_loading_percent if value is not None]
        stress_values = [value for value in predictions.stress_score if value is not None]
        all_values = [
            *v_min_values,
            *v_max_values,
            *edge_values,
            *trafo_values,
            *stress_values,
        ]
        coverage = {
            "v_min_pu": len(v_min_values),
            "v_max_pu": len(v_max_values),
            "worst_edge_loading_percent": len(edge_values),
            "worst_trafo_loading_percent": len(trafo_values),
        }
        if any(count != HORIZON_STEPS for count in coverage.values()):
            reasons.append("unavailable_prediction")
        if not all(math.isfinite(value) for value in all_values):
            reasons.append("non_finite_prediction")
        if v_min_values and min(v_min_values) < voltage_lower_limit:
            reasons.append(PREDICTED_VOLTAGE_VIOLATION)
        if v_max_values and max(v_max_values) > voltage_upper_limit:
            reasons.append(PREDICTED_VOLTAGE_VIOLATION)
        max_loading = max([*edge_values, *trafo_values], default=0.0)
        if max_loading > thermal_limit_percent:
            reasons.append(PREDICTED_THERMAL_VIOLATION)
        status = "fail" if reasons else "pass"
        return GateDecision(
            name="physics",
            status=status,
            reason_codes=reasons,
            details={
                "voltage_lower_limit_pu": voltage_lower_limit,
                "voltage_upper_limit_pu": voltage_upper_limit,
                "thermal_limit_percent": thermal_limit_percent,
                "min_voltage_pu": min(v_min_values) if v_min_values else None,
                "max_voltage_pu": max(v_max_values) if v_max_values else None,
                "max_loading_percent": max_loading,
                "complete_steps_by_series": coverage,
                "method": "prediction_sanity_with_distribution_voltage_thermal_limits",
            },
        )
