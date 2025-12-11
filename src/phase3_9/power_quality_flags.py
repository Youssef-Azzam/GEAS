"""Power quality and harmonics readiness flags for Phase 3.9.

Harmonic distortion from EV chargers is NOT modelled in Phase 3.9.
This module provides classification flags and a readiness gate so that
downstream consumers (Phase 4, GNN) know the limitation explicitly.

Harmonic risk classification:
- low:    slow AC charger, < 7.4 kW, standard IEC filter assumed
- medium: fast AC charger, 7.4–22 kW
- high:   DC rapid charger, > 22 kW (significant THD without active PFC)
- unknown: charger type not identified

All candidates carry harmonic_not_yet_validated=True.
High EV capacity areas carry pq_review_required=True.
"""

from __future__ import annotations


import pandas as pd


# Thresholds for harmonic risk classification
MEDIUM_EV_KW_THRESHOLD = 7.4
HIGH_EV_KW_THRESHOLD = 22.0
HIGH_EV_SITE_PQ_REVIEW_THRESHOLD_KW = 100.0  # total site capacity


def classify_harmonic_risk(
    charger_capacity_kw: float,
    charger_type: str | None = None,
) -> str:
    """Return harmonic risk class for a single EV charger.

    Parameters
    ----------
    charger_capacity_kw: Charger rated capacity in kW.
    charger_type: Optional charger type string (ac_slow, ac_fast, dc_rapid, unknown).

    Returns
    -------
    "low" | "medium" | "high" | "unknown"
    """
    kw = float(charger_capacity_kw) if charger_capacity_kw else 0.0
    if charger_type and charger_type.lower() in ("dc_rapid", "dc", "rapid"):
        return "high"
    if kw >= HIGH_EV_KW_THRESHOLD:
        return "high"
    if kw >= MEDIUM_EV_KW_THRESHOLD:
        return "medium"
    if kw > 0:
        return "low"
    return "unknown"


def add_power_quality_flags(demand_points: pd.DataFrame) -> pd.DataFrame:
    """Add harmonic_risk_class, harmonic_model_status, pq_review_required to demand_points.

    All demand points carry harmonic_not_yet_validated=True.
    Public EV demand points with high total capacity carry pq_review_required=True.
    """
    df = demand_points.copy()
    harmonic_risk = []
    harmonic_model_status = []
    pq_review_required = []
    charger_power_kw = []
    charger_type_class = []

    for row in df.itertuples(index=False):
        demand_type = str(getattr(row, "demand_type", "") or "")
        if demand_type in ("public_ev", "depot"):
            ev_capacity = float(getattr(row, "p_ev_capacity_kw", 0.0) or 0.0)
            charger_type = str(getattr(row, "charger_type", "") or "")
            risk = classify_harmonic_risk(ev_capacity, charger_type or None)
            harmonic_risk.append(risk)
            harmonic_model_status.append("not_modelled")
            pq_review_required.append(ev_capacity >= HIGH_EV_SITE_PQ_REVIEW_THRESHOLD_KW)
            charger_power_kw.append(ev_capacity)
            charger_type_class.append(charger_type or ("dc_rapid_or_large_ac" if ev_capacity >= HIGH_EV_KW_THRESHOLD else "ac_or_unknown"))
        else:
            harmonic_risk.append("low")
            harmonic_model_status.append("not_modelled")
            pq_review_required.append(False)
            charger_power_kw.append(0.0)
            charger_type_class.append("not_ev_charger")

    df["charger_power_kw"] = charger_power_kw
    df["charger_type_class"] = charger_type_class
    df["harmonic_risk_class"] = harmonic_risk
    df["harmonic_model_status"] = harmonic_model_status
    df["pq_review_required"] = pq_review_required
    df["harmonic_not_yet_validated"] = True
    return df


def candidate_pq_review_required(demand_points: pd.DataFrame) -> bool:
    """Return True if any demand point in this candidate requires PQ review."""
    if "pq_review_required" not in demand_points.columns:
        demand_points = add_power_quality_flags(demand_points)
    return bool(demand_points["pq_review_required"].any())
