"""Deterministic phase assignment for Phase 3.9 demand points.

Phase assignment is not physically observed — it is a modelling assumption for
future three-phase unbalanced analysis. This module provides a deterministic,
hash-based assignment so that repeated runs yield identical results.

The balanced three-phase pandapower model used in Phase 3.9 does NOT use
phase assignments. They are exported for auditability and to enable downstream
three-phase unbalanced studies.

Key equations
-------------
phase_index = hash(demand_point_id) mod 3
phase = ["A", "B", "C"][phase_index]

Per-feeder imbalance proxy:
    P_A, P_B, P_C = sum of P_kw for each phase on feeder
    mean_P = (P_A + P_B + P_C) / 3
    imbalance_ratio = max(|P_A - mean|, |P_B - mean|, |P_C - mean|) / mean
    (0.0 = perfectly balanced, 1.0 = all load on one phase)
"""

from __future__ import annotations

import hashlib

import pandas as pd


# Phase connection labels
PHASE_LABELS = ("A", "B", "C")
SINGLE_PHASE_CAPACITY_KW_THRESHOLD = 22.0   # EV >= this gets 3-phase ABC
DEPOT_DEFAULT = "ABC"


def assign_phases(
    demand_points: pd.DataFrame,
    *,
    feeder_groups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assign phase connection to each demand point and compute feeder imbalance.

    Parameters
    ----------
    demand_points:
        DataFrame with at least: demand_point_id, demand_type, p_base_kw,
        p_ev_capacity_kw (optional).
    feeder_groups:
        Optional DataFrame with demand_point_id -> feeder_id mapping. If None,
        imbalance proxy is not computed.

    Returns
    -------
    demand_points with added columns:
        phase_connection, phase_assignment_method, phase_assignment_confidence
    """
    df = demand_points.copy()
    phases = []
    methods = []
    confidences = []

    for row in df.itertuples(index=False):
        demand_id = str(row.demand_point_id)
        demand_type = str(getattr(row, "demand_type", "domestic"))
        ev_capacity = float(getattr(row, "p_ev_capacity_kw", 0.0) or 0.0)

        phase, method, confidence = _assign_single(demand_id, demand_type, ev_capacity)
        phases.append(phase)
        methods.append(method)
        confidences.append(confidence)

    df["phase_connection"] = phases
    df["phase_assignment_method"] = methods
    df["phase_assignment_confidence"] = confidences
    return df


def _assign_single(
    demand_id: str,
    demand_type: str,
    ev_capacity_kw: float,
) -> tuple[str, str, str]:
    """Return (phase, method, confidence) for one demand point."""
    if demand_type == "depot":
        return DEPOT_DEFAULT, "depot_default_three_phase", "low"
    if demand_type == "public_ev" and ev_capacity_kw >= SINGLE_PHASE_CAPACITY_KW_THRESHOLD:
        return "ABC", "large_ev_default_three_phase", "low"
    # Deterministic single-phase assignment via hash
    phase_index = _hash_phase(demand_id)
    return PHASE_LABELS[phase_index], "deterministic_hash_mod3", "low"


def _hash_phase(demand_id: str) -> int:
    """Return stable phase index 0/1/2 for a demand point ID."""
    digest = hashlib.sha256(demand_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 3


def compute_feeder_imbalance_proxy(
    demand_points: pd.DataFrame,
    feeder_id_col: str = "feeder_id",
) -> pd.DataFrame:
    """Compute per-feeder phase imbalance proxy.

    Returns DataFrame with: feeder_id, P_A_kw, P_B_kw, P_C_kw, mean_P_kw, imbalance_ratio.
    imbalance_ratio = max(|P_X - mean|) / mean   where mean > 0, else 0.0.
    """
    if "phase_connection" not in demand_points.columns:
        raise ValueError("demand_points must have phase_connection column; run assign_phases first")
    if feeder_id_col not in demand_points.columns:
        return pd.DataFrame(columns=["feeder_id", "P_A_kw", "P_B_kw", "P_C_kw", "mean_P_kw", "imbalance_ratio"])

    rows = []
    for feeder_id, group in demand_points.groupby(feeder_id_col):
        p_a = float(group.loc[group["phase_connection"] == "A", "p_base_kw"].sum())
        p_b = float(group.loc[group["phase_connection"] == "B", "p_base_kw"].sum())
        p_c = float(group.loc[group["phase_connection"] == "C", "p_base_kw"].sum())
        mean_p = (p_a + p_b + p_c) / 3.0
        if mean_p > 0:
            imbalance = max(abs(p_a - mean_p), abs(p_b - mean_p), abs(p_c - mean_p)) / mean_p
        else:
            imbalance = 0.0
        rows.append({
            "feeder_id": feeder_id,
            "P_A_kw": p_a,
            "P_B_kw": p_b,
            "P_C_kw": p_c,
            "mean_P_kw": mean_p,
            "imbalance_ratio": imbalance,
        })
    return pd.DataFrame(rows)
