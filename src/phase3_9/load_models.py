"""ADMD/diversification load models for Phase 3.9 RNM-lite demand estimation.

All equations are physically grounded. No load is invented; when data are
insufficient, confidence is set low and truth_status is flagged.

Key reference:
  ADMD curve: P_admd(n) = P_asymptotic + (P_single - P_asymptotic) * exp(-(n-1)/tau)
  Q from P:   Q = P * tan(arccos(pf))
  EV bus:     P_ev = P_capacity * utilisation_factor * coincidence_factor
"""

from __future__ import annotations

from math import acos, exp, tan
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Default ADMD parameters (overridden by YAML config)
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "domestic": {
        "p_single_kw": 4.0,
        "p_asymptotic_kw": 1.5,
        "tau_customers": 12,
        "power_factor": 0.95,
    },
    "mixed": {
        "diversity_factor": 0.70,
        "power_factor": 0.95,
    },
    "commercial": {
        "diversity_factor": 0.60,
        "power_factor": 0.95,
    },
    "public_ev_existing": {
        "utilisation_factor": 0.08,
        "coincidence_factor": 0.35,
        "power_factor": 0.99,
    },
}

_MODEL_VERSION = "phase3_9_1_admd_diversified"


# ---------------------------------------------------------------------------
# Core math helpers
# ---------------------------------------------------------------------------

def q_from_power_factor(p_kw: float, pf: float) -> float:
    """Return reactive power kvar from real power and power factor.

    Q_kvar = P_kw * tan(arccos(pf))
    """
    p = max(0.0, float(p_kw))
    pf = min(max(float(pf), 0.001), 1.0)
    if p == 0.0 or pf >= 1.0:
        return 0.0
    return p * tan(acos(pf))


def admd_kw_per_customer(
    n: int,
    p_single_kw: float,
    p_asymptotic_kw: float,
    tau: float,
) -> float:
    """After-diversity maximum demand per customer (kW) for a group of n.

    P_admd(n) = P_asymptotic + (P_single - P_asymptotic) * exp(-(n-1)/tau)

    Parameters
    ----------
    n               Number of customers in the group.
    p_single_kw     Single-customer peak demand (kW).
    p_asymptotic_kw Asymptotic demand per customer for large groups (kW).
    tau             Diversification decay constant (customers).
    """
    n = max(1, int(n))
    p_single = float(p_single_kw)
    p_asym = float(p_asymptotic_kw)
    tau_val = max(1.0, float(tau))
    return p_asym + (p_single - p_asym) * exp(-(n - 1) / tau_val)


def domestic_cluster_load(
    n: int,
    p_single_kw: float = _DEFAULTS["domestic"]["p_single_kw"],
    p_asymptotic_kw: float = _DEFAULTS["domestic"]["p_asymptotic_kw"],
    tau: float = _DEFAULTS["domestic"]["tau_customers"],
    power_factor: float = _DEFAULTS["domestic"]["power_factor"],
) -> tuple[float, float]:
    """Compute diversified domestic cluster P/Q for n customers.

    Returns
    -------
    (P_kw, Q_kvar)
    """
    per_customer = admd_kw_per_customer(n, p_single_kw, p_asymptotic_kw, tau)
    p_kw = max(0.0, n * per_customer)
    q_kvar = q_from_power_factor(p_kw, power_factor)
    return p_kw, q_kvar


def commercial_cluster_load(
    sum_peak_kw: float,
    diversity_factor: float = _DEFAULTS["commercial"]["diversity_factor"],
    power_factor: float = _DEFAULTS["commercial"]["power_factor"],
) -> tuple[float, float]:
    """Compute diversified commercial cluster P/Q.

    P_kw = sum_peak_kw * diversity_factor
    Returns (P_kw, Q_kvar).
    """
    p_kw = max(0.0, float(sum_peak_kw) * float(diversity_factor))
    q_kvar = q_from_power_factor(p_kw, power_factor)
    return p_kw, q_kvar


def mixed_cluster_load(
    sum_peak_kw: float,
    diversity_factor: float = _DEFAULTS["mixed"]["diversity_factor"],
    power_factor: float = _DEFAULTS["mixed"]["power_factor"],
) -> tuple[float, float]:
    """Compute diversified mixed-use cluster P/Q."""
    p_kw = max(0.0, float(sum_peak_kw) * float(diversity_factor))
    q_kvar = q_from_power_factor(p_kw, power_factor)
    return p_kw, q_kvar


def public_ev_bus_load(
    capacity_kw: float,
    utilisation_factor: float = _DEFAULTS["public_ev_existing"]["utilisation_factor"],
    coincidence_factor: float = _DEFAULTS["public_ev_existing"]["coincidence_factor"],
    power_factor: float = _DEFAULTS["public_ev_existing"]["power_factor"],
) -> tuple[float, float]:
    """Compute existing-state public EV bus P/Q.

    P_ev = capacity_kw * utilisation_factor * coincidence_factor
    """
    p_kw = max(0.0, float(capacity_kw) * float(utilisation_factor) * float(coincidence_factor))
    q_kvar = q_from_power_factor(p_kw, power_factor)
    return p_kw, q_kvar


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

class LoadModelConfig:
    """Holds parsed ADMD/diversity parameters from YAML load_model section."""

    def __init__(self, params: dict[str, Any]) -> None:
        self._params = params

    # Domestic
    @property
    def domestic_p_single_kw(self) -> float:
        return float(self._params.get("domestic", {}).get("p_single_kw", _DEFAULTS["domestic"]["p_single_kw"]))

    @property
    def domestic_p_asymptotic_kw(self) -> float:
        return float(self._params.get("domestic", {}).get("p_asymptotic_kw", _DEFAULTS["domestic"]["p_asymptotic_kw"]))

    @property
    def domestic_tau(self) -> float:
        return float(self._params.get("domestic", {}).get("tau_customers", _DEFAULTS["domestic"]["tau_customers"]))

    @property
    def domestic_pf(self) -> float:
        return float(self._params.get("domestic", {}).get("power_factor", _DEFAULTS["domestic"]["power_factor"]))

    # Mixed
    @property
    def mixed_diversity_factor(self) -> float:
        return float(self._params.get("mixed", {}).get("diversity_factor", _DEFAULTS["mixed"]["diversity_factor"]))

    @property
    def mixed_pf(self) -> float:
        return float(self._params.get("mixed", {}).get("power_factor", _DEFAULTS["mixed"]["power_factor"]))

    # Commercial
    @property
    def commercial_diversity_factor(self) -> float:
        return float(self._params.get("commercial", {}).get("diversity_factor", _DEFAULTS["commercial"]["diversity_factor"]))

    @property
    def commercial_pf(self) -> float:
        return float(self._params.get("commercial", {}).get("power_factor", _DEFAULTS["commercial"]["power_factor"]))

    # Public EV
    @property
    def ev_utilisation_factor(self) -> float:
        return float(self._params.get("public_ev_existing", {}).get("utilisation_factor", _DEFAULTS["public_ev_existing"]["utilisation_factor"]))

    @property
    def ev_coincidence_factor(self) -> float:
        return float(self._params.get("public_ev_existing", {}).get("coincidence_factor", _DEFAULTS["public_ev_existing"]["coincidence_factor"]))

    @property
    def ev_pf(self) -> float:
        return float(self._params.get("public_ev_existing", {}).get("power_factor", _DEFAULTS["public_ev_existing"]["power_factor"]))


def load_model_config_from_yaml(config_path: str | Path) -> LoadModelConfig:
    """Parse the load_model section from a Phase 3.9 YAML config."""
    path = Path(config_path)
    if not path.exists():
        return LoadModelConfig({})
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return LoadModelConfig(raw.get("load_model", {}))


def model_version() -> str:
    """Return the load model version string for provenance tagging."""
    return _MODEL_VERSION
