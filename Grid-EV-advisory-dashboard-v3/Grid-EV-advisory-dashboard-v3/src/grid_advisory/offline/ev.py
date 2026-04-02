
import pandapower as pp
import numpy as np
import logging
from typing import List

from .logging import get_logger

logger = get_logger("EVGen")

def setup_ev_loads(net: pp.pandapowerNet, candidate_buses: List[int]) -> np.ndarray:
    """
    Creates EV loads on the specified buses.
    
    Args:
        net: pandapower net.
        candidate_buses: list of bus indices where EV stations are added.
        
    Returns:
        np.ndarray: Indices of the created EV loads in net.load.
    """
    if len(candidate_buses) == 0:
        logger.warning("No EV candidate buses provided.")
        return np.array([], dtype=int)
        
    # Create loads with p_mw=0 initially. 
    # We use scaling=1.0 and update p_mw directly in the loop, or update scaling?
    # Updating p_mw is clearer if base is 0.
    # Actually, if base is 0, scaling doesn't work.
    # Let's set base p_mw = 1.0 MW so we can use scaling = actual MW.
    # Or just update p_mw. Updating p_mw directly is robust.
    
    ev_load_indices = pp.create_loads(
        net, 
        buses=candidate_buses, 
        p_mw=0.0, 
        q_mvar=0.0, 
        name=["EV Admin"] * len(candidate_buses),
        type="EV"
    )
    
    logger.info(f"Created {len(candidate_buses)} EV loads.")
    return np.array(ev_load_indices, dtype=int)

def apply_ev_injections(net: pp.pandapowerNet, ev_load_idx: np.ndarray, total_p_mw: float):
    """
    Updates the P_MW of EV loads to sum up to total_p_mw.
    Distributes uniformly for now.
    
    Args:
        net: pandapower net.
        ev_load_idx: indices of EV loads in net.load.
        total_p_mw: Total active power to inject across all EVs at this step.
    """
    if len(ev_load_idx) == 0:
        return
        
    n_ev = len(ev_load_idx)
    p_per_station = total_p_mw / n_ev
    
    # Update P_MW
    # We assume 'ev_load_idx' are valid indices in net.load
    net.load.loc[ev_load_idx, "p_mw"] = p_per_station
    net.load.loc[ev_load_idx, "q_mvar"] = 0.0 # Unity PF
