"""OPF AC-EV surrogate training helpers.

This package is intentionally separate from ``pf_opf_v2`` and the older
``opf_proxy`` helpers.  It trains from solver-backed ``opf_ac_ev`` labels:
radial branch-flow SOCP schedule labels that were post-validated with
nonlinear AC power flow.
"""

from __future__ import annotations

__all__ = [
    "OPF_AC_EV_SURROGATE_VERSION",
]

OPF_AC_EV_SURROGATE_VERSION = "opf_ac_ev_surrogate_v1_2026_06_15"
