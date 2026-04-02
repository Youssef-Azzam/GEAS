
from dataclasses import dataclass
import numpy as np
from typing import List, Optional

@dataclass
class Scenario:
    """
    Defines a specific grid condition + EV request shape (normalized).
    Does NOT include the total power magnitude (alpha), which is the target of search.
    """
    # Time
    t_start_idx: int
    horizon_steps: int
    
    # Locations
    ev_bus_ids: List[int]
    
    # Shape (Normalized, usually max=1.0)
    # Length must match horizon_steps
    ev_schedule_shape: np.ndarray 
    
    # Metadata
    profile_id: str = "default"  # which background profile set is active
    
    def to_dict(self):
        """Serialization helper."""
        return {
            "t_start": self.t_start_idx,
            "horizon": self.horizon_steps,
            "ev_buses": self.ev_bus_ids,
            "profile": self.profile_id
            # optimize: don't store schedule here if it's standard? 
            # or store name of shape? For now, raw array is flexible.
        }
