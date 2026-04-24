"""Voltage taxonomy and hard compatibility rules for Phase 3.9.

Phase 3.9 must never represent an MV/LV transition as a line. This module
keeps voltage classification and endpoint compatibility checks in one place so
builders and QA use the same rule set.
"""

from __future__ import annotations

from math import isclose
from typing import Any


LV_VOLTAGES_KV = (0.4,)
MV_VOLTAGES_KV = (6.6, 10.0, 11.0, 20.0)
HV_VOLTAGES_KV = (33.0, 66.0)
EHV_MIN_KV = 132.0

VOLTAGE_CLASS_LV = "LV"
VOLTAGE_CLASS_MV = "MV"
VOLTAGE_CLASS_HV = "HV"
VOLTAGE_CLASS_EHV = "EHV"
VOLTAGE_CLASS_UNKNOWN = "UNKNOWN"

LINE_EDGE_KINDS = {"line", "lv_line", "mv_line", "cable", "synthetic_line"}
SWITCH_EDGE_KINDS = {"switch", "lv_switch", "mv_switch"}
TRANSFORMER_EDGE_KINDS = {"transformer", "mv_lv_transformer", "trafo"}

PUBLIC_EV_DEFAULT_VN_KV = 0.4
DEFAULT_LARGE_EV_MV_THRESHOLD_KW = 1000.0


class VoltageRuleError(ValueError):
    """Raised when a Phase 3.9 voltage compatibility rule is violated."""


def classify_voltage(vn_kv: Any, *, tolerance_kv: float = 1e-6) -> str:
    """Return the Phase 3.9 voltage class for a nominal voltage in kV."""

    vn = _positive_voltage(vn_kv)
    if _matches(vn, LV_VOLTAGES_KV, tolerance_kv):
        return VOLTAGE_CLASS_LV
    if _matches(vn, MV_VOLTAGES_KV, tolerance_kv):
        return VOLTAGE_CLASS_MV
    if _matches(vn, HV_VOLTAGES_KV, tolerance_kv):
        return VOLTAGE_CLASS_HV
    if vn >= EHV_MIN_KV:
        return VOLTAGE_CLASS_EHV
    return VOLTAGE_CLASS_UNKNOWN


def validate_line_voltage(vn_from: Any, vn_to: Any, *, tolerance_kv: float = 1e-6) -> bool:
    """Return true only when a line-like edge has equal endpoint voltages."""

    return isclose(
        _positive_voltage(vn_from),
        _positive_voltage(vn_to),
        abs_tol=tolerance_kv,
    )


def assert_line_voltage(vn_from: Any, vn_to: Any, *, tolerance_kv: float = 1e-6) -> None:
    """Raise when a line-like edge attempts a voltage transition."""

    if not validate_line_voltage(vn_from, vn_to, tolerance_kv=tolerance_kv):
        raise VoltageRuleError(
            "Line-like edges must connect endpoints with the same nominal voltage. "
            "Use a transformer for voltage transitions."
        )


def validate_switch_voltage(vn_from: Any, vn_to: Any, *, tolerance_kv: float = 1e-6) -> bool:
    """Return true when a switch connects normally compatible voltage levels."""

    return validate_line_voltage(vn_from, vn_to, tolerance_kv=tolerance_kv)


def validate_transformer_voltage_transition(
    vn_hv: Any,
    vn_lv: Any,
    *,
    tolerance_kv: float = 1e-6,
) -> bool:
    """Return true when a transformer represents a real voltage transition."""

    hv = _positive_voltage(vn_hv)
    lv = _positive_voltage(vn_lv)
    return hv > lv and not isclose(hv, lv, abs_tol=tolerance_kv)


def public_ev_default_voltage(
    *,
    p_capacity_kw: float | None = None,
    explicitly_mv_connected: bool = False,
    large_mv_threshold_kw: float = DEFAULT_LARGE_EV_MV_THRESHOLD_KW,
) -> float:
    """Return the default connection voltage for a public EV station."""

    if explicitly_mv_connected:
        return 11.0
    if p_capacity_kw is not None and float(p_capacity_kw) >= large_mv_threshold_kw:
        return 11.0
    return PUBLIC_EV_DEFAULT_VN_KV


def _matches(vn_kv: float, candidates: tuple[float, ...], tolerance_kv: float) -> bool:
    return any(isclose(vn_kv, candidate, abs_tol=tolerance_kv) for candidate in candidates)


def _positive_voltage(value: Any) -> float:
    try:
        vn = float(value)
    except (TypeError, ValueError) as exc:
        raise VoltageRuleError(f"Invalid nominal voltage: {value!r}") from exc
    if vn <= 0:
        raise VoltageRuleError(f"Nominal voltage must be positive, got {vn!r}")
    return vn
