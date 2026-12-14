from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def conformal_interval(residuals: pd.Series, alpha: float = 0.05) -> dict[str, float]:
    values = pd.to_numeric(residuals, errors="coerce").abs().dropna().to_numpy()
    if len(values) < 20:
        return {"available": False, "reason": "not_enough_calibration_rows", "alpha": alpha}
    q = float(np.quantile(values, min(1.0, np.ceil((len(values) + 1) * (1 - alpha)) / len(values))))
    return {"available": True, "alpha": alpha, "absolute_error_quantile": q, "calibration_rows": int(len(values))}


def entropy_ood_scores(probabilities: np.ndarray) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs)).sum(axis=1)


def simple_physical_explanations(labels: pd.DataFrame, top_n: int = 20) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "critical_node_id" in labels:
        out["top_critical_nodes"] = labels["critical_node_id"].astype(str).value_counts().head(top_n).to_dict()
    if "critical_edge_id" in labels:
        out["top_critical_edges"] = labels["critical_edge_id"].astype(str).value_counts().head(top_n).to_dict()
    if "scenario_family" in labels and "primary_class" in labels:
        out["violation_scenario_families"] = (
            labels[labels["primary_class"].astype(str).isin(["VIOLATION", "INFEASIBLE"])]["scenario_family"]
            .astype(str)
            .value_counts()
            .head(top_n)
            .to_dict()
        )
    return out
