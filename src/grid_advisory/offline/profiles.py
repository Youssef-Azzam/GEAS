
import pandapower as pp
import pandas as pd
import numpy as np
import logging

from .logging import get_logger
from .units import BASE_TIMESTEP_MIN

logger = get_logger("Profiles")

def get_time_index(net: pp.pandapowerNet) -> pd.DatetimeIndex:
    """
    Extracts and validates the master time index from the net profiles.
    Assumes 'load' or 'sgen' profiles define the time basis.
    """
    profiles = net.profiles
    
    # Try finding provided tables
    candidates = ["load", "sgen", "storage", "pv"]
    found_df = None
    for c in candidates:
        if c in profiles and isinstance(profiles[c], pd.DataFrame):
            found_df = profiles[c]
            break
            
    if found_df is None:
        raise ValueError("No profile DataFrames found in net.profiles!")
        
    time_index = found_df.index
    
    if not isinstance(time_index, pd.DatetimeIndex):
        # Try converting? Or fail? SimBench usually provides DateTimeIndex.
        # But if it's just steps [0, 1, 2], we should probably convert to mock datetimes?
        # For Phase 1 strictness, let's Require DatetimeIndex.
        # But wait, SimBench sometimes gives integers.
        # Let's inspect type.
        if isinstance(time_index, pd.RangeIndex) or isinstance(time_index, pd.Index):
             # check dtype
             if not np.issubdtype(time_index.dtype, np.datetime64):
                 logger.warning(f"Profile index is not DatetimeIndex (dtype={time_index.dtype}).")
                 # We'll allow it but warn.
    
    # Check resolution
    if isinstance(time_index, pd.DatetimeIndex) and len(time_index) > 1:
        dt = (time_index[1] - time_index[0]).total_seconds() / 60.0
        if not np.isclose(dt, BASE_TIMESTEP_MIN):
             logger.warning(f"Time step is {dt} min, expected {BASE_TIMESTEP_MIN} min!")
             
    return time_index

def apply_background_injections(net: pp.pandapowerNet, t_idx: int):
    """
    Updates net.load.p_mw/q_mvar/scaling and net.sgen.p_mw etc. 
    based on the profile at integer integer t_idx.
    
    This function modifies the net in-place.
    """
    
    # 1. Update Loads
    # Strategy: net.load['scaling'] = profile_value
    # Preserves p_mw/q_mvar as base values.
    # Note: SimBench profiles are multipliers usually.
    
    # Get time label from index (if possible) or just use integer row
    # Ideally we use .iloc[t_idx] on the profile DF.
    
    if "load" in net.profiles and "profile" in net.load.columns:
        prof_df = net.profiles["load"]
        if t_idx < 0 or t_idx >= len(prof_df):
            raise IndexError(f"Time index {t_idx} out of bounds for load profile (len {len(prof_df)})")
            
        # Get row of multipliers: Series where index = profile_name
        current_step = prof_df.iloc[t_idx] 
        
        # We need to map: load_idx -> profile_name -> multiplier
        # Vectorized approach:
        # 1. Get array of profile names from net.load
        # 2. Map to multipliers using pandas map/reindex
        
        # Optimization: pre-compute binding check?
        # For Phase 1, straightforward pandas map is fine.
        
        load_profiles = net.load["profile"]
        # Map profile names to values
        # If a load has no profile (NaN), what do we do? Keep scaling=1.0?
        # SimBench: usually all have profiles.
        
        scaling_factors = load_profiles.map(current_step)
        
        # Apply
        # Handle missing profiles (NaN in scaling_factors)
        # If profile col was NaN, scaling_factors is NaN.
        # We should probably leave scaling untouched or set to 1?
        # Let's fillna(1.0)
        
        scale_vec = scaling_factors.fillna(1.0).values
        net.load["scaling"] = scale_vec
        
    # 2. Update SGens
    if "renewables" in net.profiles and "profile" in net.sgen.columns:
         # SimBench often calls it 'renewables' or 'sgen' ... need to check keys
         # In our synthetic one we called it 'renewables'.
         prof_key = "renewables"
    elif "sgen" in net.profiles:
         prof_key = "sgen"
    else:
         prof_key = None
         
    if prof_key and "profile" in net.sgen.columns:
        prof_df = net.profiles[prof_key]
        if t_idx < len(prof_df):
             current_step = prof_df.iloc[t_idx]
             sgen_profiles = net.sgen["profile"]
             scaling_factors = sgen_profiles.map(current_step)
             net.sgen["scaling"] = scaling_factors.fillna(1.0).values
