
import pandapower as pp
import numpy as np
from typing import Tuple, Dict, Any

from .logging import get_logger
from .scenarios import Scenario
from .labeling import label_horizon, LabelResult
from .ev import setup_ev_loads

logger = get_logger("BoundarySearch")

def find_boundary(
    net: pp.pandapowerNet,
    scenario: Scenario,
    alpha_min: float = 0.0,
    tol: float = 0.1 # MW tolerance
) -> Tuple[float, LabelResult]:
    """
    Finds the maximum alpha (total EV MW) such that the scenario is feasible.
    Returns (alpha_max, last_result).
    """
    
    # 1. Setup EV loads (once per search)
    # In a full pipeline, we might reuse net, so we need to be careful not to accumulate loads?
    # For Phase 1, we assume 'net' is a fresh copy or we clean up?
    # To be safe, let's create loads, run search, then maybe remove them?
    # Or rely on caller to discard 'net'. The factory loop usually loads net freshly or copies it.
    
    ev_idx = setup_ev_loads(net, scenario.ev_bus_ids)
    
    # 2. Check Feasibility at 0 (Baseline)
    res_0 = label_horizon(net, scenario.t_start_idx, scenario.horizon_steps, 
                          ev_idx, 0.0, scenario.ev_schedule_shape)
    
    if not res_0.feasible:
        logger.warning(f"Scenario infeasible at alpha=0! Reason: {res_0.fail_reason} V_min={res_0.min_vm_pu}")
        return 0.0, res_0
        
    # 3. Exponential Search for Upper Bound
    low = 0.0
    high = 1.0 # 1 MW start
    last_feasible_res = res_0
    
    max_search_iter = 20
    found_high = False
    
    for _ in range(max_search_iter):
        res = label_horizon(net, scenario.t_start_idx, scenario.horizon_steps, 
                            ev_idx, high, scenario.ev_schedule_shape)
        if res.feasible:
            low = high
            high *= 2.0
            last_feasible_res = res
            if high > 10000.0: # Safety break (10 GW)
                logger.warning("Alpha unbounded? Stopping at 10GW.")
                return 10000.0, res
        else:
            found_high = True
            break
            
    if not found_high:
        return high, last_feasible_res # Should not happen unless unbounded
        
    # 4. Binary Search
    # Invariant: low is feasible, high is infeasible
    
    while (high - low) > tol:
        mid = (low + high) / 2.0
        res = label_horizon(net, scenario.t_start_idx, scenario.horizon_steps, 
                            ev_idx, mid, scenario.ev_schedule_shape)
                            
        if res.feasible:
            low = mid
            last_feasible_res = res
        else:
            high = mid
            
    # Return low (conservative max)
    return low, last_feasible_res
