
from dataclasses import dataclass
from typing import List, Optional
import pandapower as pp
import numpy as np

from .logging import get_logger
from .constraints import DEFAULT_VOLTAGE_LIMITS, DEFAULT_LOADING_LIMITS, VoltageLimits, LoadingLimits
from .profiles import apply_background_injections
from .ev import apply_ev_injections

logger = get_logger("Labeling")

@dataclass
class LabelResult:
    feasible: bool
    fail_reason: Optional[str] = None
    
    # Metrics over horizon
    min_vm_pu: float = 1.0
    max_line_loading: float = 0.0
    max_trafo_loading: float = 0.0
    
    # Worst offenders (optional, useful for GNN supervision)
    worst_bus_idx: int = -1
    worst_line_idx: int = -1

def label_horizon(
    net: pp.pandapowerNet,
    t_start: int,
    horizon_steps: int,
    ev_load_idx: np.ndarray,
    alpha_mw: float,
    ev_schedule: np.ndarray,
    v_limits: VoltageLimits = DEFAULT_VOLTAGE_LIMITS,
    l_limits: LoadingLimits = DEFAULT_LOADING_LIMITS
) -> LabelResult:
    """
    Simulates the grid over a time horizon.
    Returns feasibility status and worst-case metrics.
    
    Args:
        net: pandapower net (modified in-place, should be reset or copied by caller if needed? 
             Actually caller usually resets state by reapplying profiles. 
             But taps might change if control enabled. 
             For pure analysis, we assume statelessness between steps or sequential state?)
             Phase 1: sequential state if storage/control used. 
             Here we just step through time.
    """
    
    # Track worst metrics
    worst_vm = 1.0
    worst_line = 0.0
    worst_trafo = 0.0
    curr_fail_reason = None
    
    wb_idx = -1
    wl_idx = -1
    
    feasible = True
    
    for k in range(horizon_steps):
        t = t_start + k
        
        # 1. Background
        try:
            apply_background_injections(net, t)
        except IndexError:
             msg = f"Time index {t} out of profile bounds."
             return LabelResult(False, fail_reason=msg)

        # 2. EV
        # Schedule is normalized curve? 
        # Or schedule is absolute MW? 
        # Task spec: "EV schedule shape (normalized curve)... alpha scales total power"
        # So: P_total(t) = alpha * schedule[k]
        
        if k < len(ev_schedule):
            p_total = alpha_mw * ev_schedule[k]
        else:
            p_total = 0.0 # Should validly match horizon
            
        apply_ev_injections(net, ev_load_idx, p_total)
        
        # 3. Power Flow
        try:
            pp.runpp(net, algorithm="nr") 
            # Note: For speed we might use "bfsw" if reliable, but we saw convergence issues.
            # Using standard nr here. If it fails, we assume infeasible scenario (voltage collapse).
        except Exception:
             # Try robust fallback? Or just fail?
             # For labeling "feasibility", non-convergence usually implies 
             # we pushed too hard. So mark as infeasible.
             return LabelResult(False, fail_reason="non_convergence")
             
        # 4. Check Limits
        # Voltage
        vm = net.res_bus.vm_pu.values
        # Only check in-service buses? standard res arrays usually ok.
        v_min_step = np.min(vm)
        v_max_step = np.max(vm)
        
        if v_min_step < worst_vm:
            worst_vm = v_min_step
            wb_idx = int(net.res_bus.vm_pu.idxmin())
            
        if v_min_step < v_limits.min_pu:
            feasible = False
            curr_fail_reason = "voltage_low"
            # We could break early, but maybe we want full worst metrics?
            # For strict labeling, we can break. For gathering data, full horizon is better.
            # Let's continues to find WORST case unless it diverges.
            
        if v_max_step > v_limits.max_pu:
            feasible = False
            curr_fail_reason = "voltage_high"

        # Line Loading
        if len(net.res_line) > 0:
            ll = net.res_line.loading_percent.values
            l_max = np.max(ll)
            if l_max > worst_line:
                worst_line = l_max
                wl_idx = int(net.res_line.loading_percent.idxmax())
                
            if l_max > l_limits.max_percent:
                feasible = False
                if curr_fail_reason is None: curr_fail_reason = "line_overload"
        
        # Trafo Loading
        if len(net.res_trafo) > 0:
            tl = net.res_trafo.loading_percent.values
            t_max = np.max(tl)
            if t_max > worst_trafo:
                worst_trafo = t_max
                
            if t_max > l_limits.max_percent:
                feasible = False
                if curr_fail_reason is None: curr_fail_reason = "trafo_overload"
            
    # End Loop
    
    return LabelResult(
        feasible=feasible,
        fail_reason=curr_fail_reason,
        min_vm_pu=float(worst_vm),
        max_line_loading=float(worst_line),
        max_trafo_loading=float(worst_trafo),
        worst_bus_idx=wb_idx,
        worst_line_idx=wl_idx
    )
