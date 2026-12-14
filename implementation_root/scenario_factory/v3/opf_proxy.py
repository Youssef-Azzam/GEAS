from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

from implementation_root.surrogate.pf_opf_v2.class_policy import canonical_class_record

from .pf_runner import ACPFResult
from .qa_gates import evaluate_pf_row


@dataclass(frozen=True)
class OPFProxyResult:
    served_fraction: float
    served_ev_kwh: float
    curtailed_ev_kwh: float
    post_control_feasible: bool
    false_safe: bool
    solver_status: str
    objective_value: float
    pf_result: ACPFResult | None

    def to_record(self) -> dict[str, object]:
        data = asdict(self)
        data["pf_result"] = None if self.pf_result is None else self.pf_result.to_record()
        return data


def solve_ev_curtailment_proxy(
    requested_ev_kwh: float,
    pf_evaluator: Callable[[float], ACPFResult],
    max_iterations: int = 12,
    tolerance: float = 1e-3,
) -> OPFProxyResult:
    """Deterministic maximum-served EV proxy using bisection.

    The evaluator receives a served fraction and returns a post-control AC PF
    result.  This wrapper does not pretend to be a full AC OPF formulation.
    """

    if requested_ev_kwh < 0:
        raise ValueError("requested_ev_kwh cannot be negative")
    low = 0.0
    high = 1.0
    best_fraction = 0.0
    best_result: ACPFResult | None = None
    last_result: ACPFResult | None = None
    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        result = pf_evaluator(mid)
        last_result = result
        row = {
            "scenario_id": "opf_proxy_candidate",
            "secondary_area_id": "candidate",
            "pf_converged": result.converged,
            "label_valid_for_gnn": result.converged,
            "v_min_pu": result.v_min_pu,
            "v_max_pu": result.v_max_pu,
            "max_line_loading_percent": result.max_line_loading_percent,
            "max_trafo_loading_percent": result.max_trafo_loading_percent,
        }
        policy = canonical_class_record(
            result.v_min_pu,
            result.v_max_pu,
            result.max_line_loading_percent,
            result.max_trafo_loading_percent,
            pf_converged=result.converged,
        )
        feasible = policy["primary_class_canonical"] == "SAFE" and evaluate_pf_row(row).status == "pass"
        if feasible:
            best_fraction = mid
            best_result = result
            low = mid
        else:
            high = mid
        if high - low <= tolerance:
            break
    served = requested_ev_kwh * best_fraction
    curtailed = max(0.0, requested_ev_kwh - served)
    false_safe = best_result is None and last_result is not None and last_result.converged
    return OPFProxyResult(
        served_fraction=float(best_fraction),
        served_ev_kwh=float(served),
        curtailed_ev_kwh=float(curtailed),
        post_control_feasible=best_result is not None,
        false_safe=bool(false_safe),
        solver_status="feasible" if best_result is not None else "no_feasible_fraction",
        objective_value=float(served),
        pf_result=best_result,
    )
