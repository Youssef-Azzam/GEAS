
import pandapower as pp
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class HeadroomPool:
    """
    Categorized bus pools based on headroom margins.
    
    Phase 1 Architecture Section 3.3.1:
    - Green pool: Positive headroom (safe to add load)
    - Yellow pool: Near-zero headroom (boundary cases)
    - Red pool: Negative headroom (already stressed)
    """
    green: List[int] = field(default_factory=list)
    yellow: List[int] = field(default_factory=list)
    red: List[int] = field(default_factory=list)
    
    # Store scores for weighted sampling
    scores: Dict[int, float] = field(default_factory=dict)
    
    @classmethod
    def from_rankings(
        cls,
        rankings: pd.DataFrame,
        margin_eps: float = 0.01,
    ) -> "HeadroomPool":
        """Create pools from ranking DataFrame."""
        pool = cls()
        
        for bus_idx, row in rankings.iterrows():
            score = row["score"]
            pool.scores[bus_idx] = score
            
            if score > margin_eps:
                pool.green.append(bus_idx)
            elif score < -margin_eps:
                pool.red.append(bus_idx)
            else:
                pool.yellow.append(bus_idx)
        
        return pool
    
    def get_all_normal(self) -> List[int]:
        """Return green + yellow buses (suitable for normal scenarios)."""
        return self.green + self.yellow


@dataclass
class SamplingPolicy:
    """
    Policy for sampling buses from headroom pools.
    """
    pools: HeadroomPool
    include_green: bool = True
    include_yellow: bool = True
    include_red: bool = False
    weight_by_score: bool = True
    
    @classmethod
    def default(cls, pools: HeadroomPool) -> "SamplingPolicy":
        """Default policy: green + yellow, no red."""
        return cls(pools=pools, include_red=False)
    
    @classmethod
    def stress_test(cls, pools: HeadroomPool) -> "SamplingPolicy":
        """Stress test policy: include red buses."""
        return cls(pools=pools, include_red=True)
    
    def sample(self, n: int, rng: np.random.Generator) -> List[int]:
        """Sample n buses according to policy."""
        candidates = []
        weights = []
        
        if self.include_green:
            candidates.extend(self.pools.green)
        if self.include_yellow:
            candidates.extend(self.pools.yellow)
        if self.include_red:
            candidates.extend(self.pools.red)
        
        if not candidates:
            return []
        
        if self.weight_by_score:
            # Weight by score (shifted to be positive)
            min_score = min(self.pools.scores.get(b, 0) for b in candidates)
            shift = max(0, -min_score + 0.01)  # Ensure all positive
            
            for b in candidates:
                weights.append(self.pools.scores.get(b, 0) + shift)
            
            weights = np.array(weights)
            weights = weights / weights.sum()
        else:
            weights = None
        
        indices = rng.choice(len(candidates), size=n, replace=True, p=weights)
        return [candidates[i] for i in indices]


def rank_buses_by_headroom(
    net: pp.pandapowerNet,
    baseline_results: pd.DataFrame,
    bus_idx: Optional[List[int]] = None,
    v_limit: float = 0.95,
    loading_limit: float = 100.0,
    w_voltage: float = 1.0,
    w_thermal: float = 0.3,
) -> pd.DataFrame:
    """
    Rank buses by available headroom (voltage + thermal margins).
    
    Phase 1 Architecture Section 3.3.1:
    - Compute voltage margin per bus: margin_v = v_min - v_limit
    - Compute thermal margin proxy: margin_th = limit - max_loading
    - Composite score: score = w_v * margin_v + w_t * margin_th
    
    Args:
        net: Pandapower network with results
        baseline_results: res_bus DataFrame from baseline PF
        bus_idx: Optional list of bus indices to rank (default: all)
        v_limit: Minimum voltage threshold (p.u.)
        loading_limit: Maximum loading threshold (%)
        w_voltage: Weight for voltage margin
        w_thermal: Weight for thermal margin
        
    Returns:
        DataFrame with columns: [bus, voltage_margin, thermal_margin, score]
        Sorted by score descending (highest headroom first)
    """
    if bus_idx is None:
        bus_idx = list(baseline_results.index)
    
    rankings = []
    
    # Get line and trafo loadings for thermal margin
    line_loadings = {}
    trafo_loadings = {}
    
    if hasattr(net, "res_line") and not net.res_line.empty:
        for idx in net.line.index:
            from_bus = net.line.at[idx, "from_bus"]
            to_bus = net.line.at[idx, "to_bus"]
            loading = net.res_line.at[idx, "loading_percent"] if idx in net.res_line.index else 0
            
            # Associate loading with both buses
            line_loadings[from_bus] = max(line_loadings.get(from_bus, 0), loading)
            line_loadings[to_bus] = max(line_loadings.get(to_bus, 0), loading)
    
    if hasattr(net, "res_trafo") and not net.res_trafo.empty:
        for idx in net.trafo.index:
            lv_bus = net.trafo.at[idx, "lv_bus"]
            loading = net.res_trafo.at[idx, "loading_percent"] if idx in net.res_trafo.index else 0
            trafo_loadings[lv_bus] = max(trafo_loadings.get(lv_bus, 0), loading)
    
    for bus in bus_idx:
        if bus not in baseline_results.index:
            continue
        
        # Voltage margin
        vm_pu = baseline_results.at[bus, "vm_pu"]
        voltage_margin = vm_pu - v_limit
        
        # Thermal margin (use max of connected elements)
        max_loading = max(
            line_loadings.get(bus, 0),
            trafo_loadings.get(bus, 0),
        )
        thermal_margin = loading_limit - max_loading
        
        # Normalize thermal margin to similar scale as voltage (0-0.1)
        # Thermal is 0-100%, voltage is ~0.9-1.1
        thermal_margin_normalized = thermal_margin / 1000.0  # 10% loading margin ~ 0.01
        
        # Composite score
        score = w_voltage * voltage_margin + w_thermal * thermal_margin_normalized
        
        rankings.append({
            "bus": bus,
            "vm_pu": vm_pu,
            "voltage_margin": voltage_margin,
            "max_loading_pct": max_loading,
            "thermal_margin": thermal_margin,
            "score": score,
        })
    
    df = pd.DataFrame(rankings)
    if not df.empty:
        df = df.set_index("bus")
        df = df.sort_values("score", ascending=False)
    
    return df


def GetCandidateBuses(net, strategy='load_buses_only') -> list:
    """
    Returns list of bus indices suitable for EV placement.
    
    Legacy API - use rank_buses_by_headroom for headroom-aware selection.
    """
    candidates = []
    
    if strategy == 'load_buses_only':
        # Buses that have a static load attached
        load_buses = net.load.bus.unique()
        candidates = list(load_buses)
        
    elif strategy == 'low_voltage':
        # Voltage < 1.0 kV ? 
        # SimBench LV is 0.4
        candidates = net.bus[net.bus.vn_kv <= 0.4].index.tolist()
        
    elif strategy == 'any_bus':
        candidates = net.bus.index.tolist()
        
    # Exclude slack?
    # Usually we don't put EVs on slack bus directly unless it's a model of the upper grid.
    # Exclude ext_grid buses.
    ext_buses = net.ext_grid.bus.unique()
    candidates = [b for b in candidates if b not in ext_buses]
    
    return sorted(list(set(candidates)))
