
from __future__ import annotations
import copy
import simbench
import pandapower as pp
import pandapower.topology as top
import networkx as nx
import logging

from .logging import get_logger

logger = get_logger("FeederLoader")

def load_simbench_net(sb_code: str, algo: str = "bfsw") -> pp.pandapowerNet:
    """
    Loads a SimBench network, prunes it to the relevant connected component(s),
    and performs a sanity power flow check.
    
    Args:
        sb_code: SimBench code string.
        algo: Power flow algorithm ('bfsw' or 'nr').
        
    Returns:
        Converged pandapowerNet.
        
    Raises:
        RuntimeError: If power flow fails to converge.
    """
    logger.info(f"Loading net: {sb_code}")
    try:
        if sb_code == "debug-mv-oberrhein":
            import pandapower.networks as nw
            import pandas as pd
            import numpy as np
            net = nw.mv_oberrhein()
            logger.info("Loaded built-in mv_oberrhein for debugging.")
            
            # Synthesize profiles mimicking SimBench structure
            # 1. Create Profile Dictionary
            net.profiles = {}
            
            # 2. Time Index (15 min for 1 day)
            n_steps = 96
            # create generic profile curve (sine wave + offset)
            t = np.linspace(0, 2*np.pi, n_steps)
            profile_data = 0.6 + 0.4 * np.sin(t) # 0.2 to 1.0 multiplier
            
            # 3. Load Profile
            # SimBench expects net.profiles["load"] to be a DF where col_name = profile_name
            net.profiles["load"] = pd.DataFrame(
                {"default_load": profile_data},
                index=pd.to_datetime("2022-01-01") + pd.to_timedelta(np.arange(n_steps)*15, unit="min")
            )
            
            # 4. Sgen Profile
            net.profiles["renewables"] = pd.DataFrame(
                {"default_sgen": profile_data}, # use same for now
                 index=net.profiles["load"].index
            )
            
            # 5. Bind elements to profiles
            net.load["profile"] = "default_load"
            net.sgen["profile"] = "default_sgen"
            
            logger.info("Injected synthetic profiles for mv_oberrhein.")
        else:
            net = simbench.get_simbench_net(sb_code)
    except Exception as e:
        logger.error(f"Failed to load net {sb_code}: {e}")
        raise

    # --- Pruning Logic ---
    # Switch Policy A: respect closed switches for connectivity
    mg = top.create_nxgraph(net, respect_switches=True)
    
    # Identify key components
    ext_grid_buses = net.ext_grid.bus.values
    if len(ext_grid_buses) > 0:
        # Keep union of components connected to ANY ext_grid
        reachable_buses = set()
        for idx, slack_bus in enumerate(ext_grid_buses):
            try:
                # Find the connected component containing this slack bus
                component = nx.node_connected_component(mg, slack_bus)
                reachable_buses.update(component)
            except KeyError:
                logger.warning(f"ext_grid bus {slack_bus} not found in graph (isolated?). Skipping.")
        
        if not reachable_buses:
             logger.warning("No ext_grid buses were reachable! Falling back to largest component.")
             # Fallback below
    else:
        logger.warning("No ext_grid in network! Using largest connected component.")
        reachable_buses = set() # Trigger fallback

    if not reachable_buses:
        # Fallback: Largest connected component
        components = sorted(nx.connected_components(mg), key=len, reverse=True)
        if len(components) > 0:
            reachable_buses = components[0]
            logger.info(f"Kept largest component with {len(reachable_buses)} buses.")
        else:
            raise RuntimeError("Network graph is empty!")
            
            
    # Apply pruning
    original_bus_count = len(net.bus)
    
    # Backup profiles explicitly because select_subnet might drop custom attributes
    profiles_backup = None
    if hasattr(net, "profiles"):
        profiles_backup = net.profiles
        
    net = pp.select_subnet(net, buses=list(reachable_buses))
    
    # Restore profiles
    if profiles_backup is not None:
        net.profiles = profiles_backup
        
    new_bus_count = len(net.bus)
    
    if new_bus_count < original_bus_count:
        logger.warning(f"Pruned network: {original_bus_count} -> {new_bus_count} buses.")

    # --- Fallback Algorithm Logic ---
    # Strategy:
    # 1. Try requested algo (usually bfsw)
    # 2. Try NR with DC initialization (robust for angles)
    # 3. Try NR with Flat start & high iterations (robust for voltage magnitude)
    
    attempts = []
    if algo == 'bfsw':
        attempts.append(('bfsw', {}))
    
    # Robust NR attempts
    attempts.append(('nr', {'init': 'dc', 'max_iteration': 50})) # DC init
    attempts.append(('nr', {'run_control': True}))               # Control loop (Taps)
    attempts.append(('nr', {'init': 'flat', 'max_iteration': 100})) # Last resort
    
    converged = False
    last_error = None
    
    for alg_name, kwargs in attempts:
        try:
            logger.info(f"Running PF with algorithm={alg_name} kwargs={kwargs}...")
            # If init=dc, we must run dcpp first? runpp(..., init='dc') does it internally?
            # Pandapower runpp with init='dc' runs DC PF internally first.
            pp.runpp(net, algorithm=alg_name, **kwargs)
            converged = True
            logger.info(f"Converged with {alg_name} {kwargs}.")
            break
        except Exception as e:
            logger.warning(f"Algorithm {alg_name} {kwargs} failed: {e}")
            last_error = e
            
    if not converged:
        # Debug dump
        logger.error("Power flow failed to converge.")
        logger.error(f"Buses: {len(net.bus)}, Lines: {len(net.line)}, Loads: {len(net.load)}")
        if len(net.ext_grid) > 0:
             logger.error(f"Slack Bus V: {net.ext_grid.vm_pu.values}")
        raise RuntimeError(f"Power flow failed with all attempted algorithms. Last error: {last_error}")

    return net
