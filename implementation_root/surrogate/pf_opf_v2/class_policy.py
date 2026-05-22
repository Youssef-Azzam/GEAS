from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from implementation_root.solver.stress_score import DEFAULT_CONFIG, StressConfig, compute_timestep_stress


CLASS_POLICY_VERSION = "class_policy_v1_2026_05_28"
PRIMARY_CLASSES = ("SAFE", "NEAR", "VIOLATION", "INFEASIBLE")
PRIMARY_SUBCLASSES = (
    "SAFE-1",
    "SAFE-2",
    "SAFE-3",
    "NEAR-1",
    "NEAR-2",
    "NEAR-3",
    "VIOLATION-1",
    "VIOLATION-2",
    "VIOLATION-3",
    "INFEASIBLE",
)


def canonical_class_record(
    v_min_pu: Any,
    v_max_pu: Any = None,
    max_line_loading_percent: Any = None,
    max_trafo_loading_percent: Any = None,
    *,
    pf_converged: Any = True,
    legacy_primary_class: Any = None,
    config: StressConfig | None = None,
) -> dict[str, Any]:
    """Return the versioned canonical class/subclass and margins for one PF row."""

    converged = _coerce_bool(pf_converged)
    stress = compute_timestep_stress(
        _finite_or_none(v_min_pu),
        _finite_or_none(v_max_pu),
        _finite_or_none(max_line_loading_percent),
        _finite_or_none(max_trafo_loading_percent),
        converged=converged,
        config=config or DEFAULT_CONFIG,
    )
    primary = str(stress.get("primary_class") or "INFEASIBLE").upper()
    subclass = "INFEASIBLE" if primary == "INFEASIBLE" else _primary_subclass(
        primary,
        stress.get("voltage_tier"),
        stress.get("line_tier"),
        stress.get("trafo_tier"),
    )
    legacy = str(legacy_primary_class or "").strip().upper()
    disagrees = bool(legacy and legacy in PRIMARY_CLASSES and legacy != primary)
    return {
        "class_policy_version": CLASS_POLICY_VERSION,
        "primary_class_canonical": primary,
        "primary_subclass": subclass,
        "canonical_policy_disagrees": disagrees,
        "false_safe_versus_canonical": bool(legacy == "SAFE" and primary != "SAFE"),
        "classification_eligible": bool(primary in PRIMARY_CLASSES),
        "regression_eligible": bool(converged and primary != "INFEASIBLE"),
        "canonical_voltage_tier": _upper_tier(stress.get("voltage_tier")),
        "canonical_line_tier": _upper_tier(stress.get("line_tier")),
        "canonical_trafo_tier": _upper_tier(stress.get("trafo_tier")),
        "canonical_margin_v_under": stress.get("margin_v_under"),
        "canonical_margin_v_over": stress.get("margin_v_over"),
        "canonical_margin_line": stress.get("margin_line"),
        "canonical_margin_trafo": stress.get("margin_trafo"),
        "canonical_stress_score": stress.get("stress_score"),
    }


def stamp_class_policy(frame: pd.DataFrame, *, legacy_class_column: str = "primary_class") -> pd.DataFrame:
    """Add canonical class-policy columns to a PF/OPF label frame."""

    if frame.empty:
        out = frame.copy()
        for column in _stamp_columns():
            if column not in out:
                out[column] = pd.Series(dtype=object)
        return out
    out = frame.copy()
    records = [
        canonical_class_record(
            row.get("v_min_pu", row.get("post_control_v_min_pu")),
            row.get("v_max_pu", row.get("post_control_v_max_pu")),
            row.get("max_line_loading_percent", row.get("post_control_max_line_loading_percent")),
            row.get("max_trafo_loading_percent", row.get("post_control_max_trafo_loading_percent")),
            pf_converged=row.get("pf_converged", row.get("post_control_pf_converged", True)),
            legacy_primary_class=row.get(legacy_class_column),
        )
        for row in out.to_dict("records")
    ]
    stamped = pd.DataFrame.from_records(records, index=out.index)
    for column in stamped.columns:
        out[column] = stamped[column]
    return out


def classes_from_pf_targets(
    v_min_pu: Any,
    max_line_loading_percent: Any,
    max_trafo_loading_percent: Any,
    v_max_pu: Any | None = None,
) -> np.ndarray:
    """Vectorized class derivation for temporal metrics and prediction exports."""

    v_min = np.asarray(v_min_pu, dtype=float)
    line = np.asarray(max_line_loading_percent, dtype=float)
    trafo = np.asarray(max_trafo_loading_percent, dtype=float)
    if v_max_pu is None:
        v_max = np.full(v_min.shape, 1.0, dtype=float)
    else:
        v_max = np.asarray(v_max_pu, dtype=float)
    v_min, line, trafo, v_max = np.broadcast_arrays(v_min, line, trafo, v_max)
    flat = [
        canonical_class_record(v_min_i, v_max_i, line_i, trafo_i)["primary_class_canonical"]
        for v_min_i, line_i, trafo_i, v_max_i in zip(v_min.ravel(), line.ravel(), trafo.ravel(), v_max.ravel())
    ]
    return np.asarray(flat, dtype=str).reshape(v_min.shape)


def subclasses_from_pf_targets(
    v_min_pu: Any,
    v_max_pu: Any,
    max_line_loading_percent: Any,
    max_trafo_loading_percent: Any,
    pf_converged: Any = True,
) -> np.ndarray:
    v_min = np.asarray(v_min_pu, dtype=float)
    v_max = np.asarray(v_max_pu, dtype=float)
    line = np.asarray(max_line_loading_percent, dtype=float)
    trafo = np.asarray(max_trafo_loading_percent, dtype=float)
    converged = np.asarray(pf_converged)
    v_min, v_max, line, trafo, converged = np.broadcast_arrays(v_min, v_max, line, trafo, converged)
    flat = [
        canonical_class_record(vmin, vmax, lmax, tmax, pf_converged=conv)["primary_subclass"]
        for vmin, vmax, lmax, tmax, conv in zip(v_min.ravel(), v_max.ravel(), line.ravel(), trafo.ravel(), converged.ravel())
    ]
    return np.asarray(flat, dtype=str).reshape(v_min.shape)


def is_safe_enough(
    pf: dict[str, Any],
    *,
    v_min_key: str = "v_min_pu",
    v_max_key: str = "v_max_pu",
    line_key: str = "max_line_loading_percent",
    trafo_key: str = "max_trafo_loading_percent",
    converged_key: str = "converged",
) -> bool:
    record = canonical_class_record(
        pf.get(v_min_key),
        pf.get(v_max_key),
        pf.get(line_key),
        pf.get(trafo_key),
        pf_converged=pf.get(converged_key, True),
    )
    return bool(record["primary_class_canonical"] == "SAFE")


def _primary_subclass(primary: str, voltage_tier: Any, line_tier: Any, trafo_tier: Any) -> str:
    candidates = [_upper_tier(voltage_tier), _upper_tier(line_tier), _upper_tier(trafo_tier)]
    matching = [tier for tier in candidates if tier.startswith(f"{primary}-")]
    if not matching:
        return f"{primary}-1"
    suffix = max(_tier_suffix(tier) for tier in matching)
    return f"{primary}-{suffix}"


def _tier_suffix(tier: str) -> int:
    try:
        return int(str(tier).split("-")[-1])
    except (TypeError, ValueError):
        return 1


def _upper_tier(value: Any) -> str:
    return str(value or "").strip().upper()


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "pass", "passed"}
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def _stamp_columns() -> list[str]:
    return [
        "class_policy_version",
        "primary_class_canonical",
        "primary_subclass",
        "canonical_policy_disagrees",
        "false_safe_versus_canonical",
        "classification_eligible",
        "regression_eligible",
        "canonical_voltage_tier",
        "canonical_line_tier",
        "canonical_trafo_tier",
        "canonical_margin_v_under",
        "canonical_margin_v_over",
        "canonical_margin_line",
        "canonical_margin_trafo",
        "canonical_stress_score",
    ]
