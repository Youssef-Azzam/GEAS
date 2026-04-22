from __future__ import annotations


SNAPSHOT_NOT_FOUND = "SNAPSHOT_NOT_FOUND"
LEAKAGE_BLOCKED = "LEAKAGE_BLOCKED"
MODEL_NOT_ACCEPTED_BLOCKS_OK = "model_not_accepted_blocks_ok"
MODEL_MOCK_BLOCKS_CONFIDENT_OK = "mock_model_blocks_confident_ok"
PROVISIONAL_MODEL_BLOCKS_CONFIDENT_OK = "provisional_model_blocks_confident_ok"
PHYSICS_FALLBACK_UNAVAILABLE = "physics_fallback_unavailable"
MODEL_EXECUTION_FAILED = "model_execution_failed"
PHYSICS_GATE_FAILED = "physics_gate_failed"
SEVERE_OOD = "severe_ood"
HIGH_UNCERTAINTY = "high_uncertainty"
PREDICTED_VOLTAGE_VIOLATION = "predicted_voltage_violation"
PREDICTED_THERMAL_VIOLATION = "predicted_thermal_violation"
COUNTER_OFFER_REQUIRES_REEVALUATION = "counter_offer_requires_reevaluation"


FORBIDDEN_RUNTIME_COLUMNS = {
    "vm_pu",
    "va_degree",
    "loading_percent",
    "p_from_kw",
    "q_from_kvar",
    "p_to_kw",
    "q_to_kvar",
    "i_from_ka",
    "i_to_ka",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "stress_score",
    "primary_class",
    "voltage_tier",
    "line_tier",
    "trafo_tier",
    "opf_solver_status",
    "post_control_feasible",
    "served_fraction",
    "curtailment_kw",
    "curtailed_ev_kw",
}
