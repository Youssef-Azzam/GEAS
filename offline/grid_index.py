"""
Grid Index and Zone Management Module.

This module provides:
1. Mapping between SimBench string IDs and Pandapower integer indices
2. Zone definitions based on transformer subtrees (LV zones)
3. Per-zone metric computation for stress visualization
4. Region/feeder discovery via BFS (for topology analysis)
"""

from typing import Dict, Any, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
import pandas as pd


@dataclass
class RegionInfo:
    """Information about a topological region (connected component or feeder)."""
    region_id: str
    buses: List[int] = field(default_factory=list)
    lines: List[int] = field(default_factory=list)
    trafos: List[int] = field(default_factory=list)
    voltage_level: Optional[str] = None  # 'LV', 'MV', 'HV'
    root_bus: Optional[int] = None  # Starting bus for BFS
    depth: int = 0  # Max depth from root
    
    @property
    def n_buses(self) -> int:
        return len(self.buses)
    
    @property
    def n_lines(self) -> int:
        return len(self.lines)


@dataclass
class ZoneDefinition:
    """Definition of a grid zone (typically LV area under a transformer)."""
    zone_id: str
    zone_type: str  # 'lv_area', 'mv_feeder', 'substation'
    transformer_id: Optional[str] = None  # For LV zones, the MV/LV transformer
    buses: List[int] = field(default_factory=list)
    lines: List[int] = field(default_factory=list)
    trafos: List[int] = field(default_factory=list)
    loads: List[int] = field(default_factory=list)
    
    @property
    def n_buses(self) -> int:
        return len(self.buses)
    
    @property
    def n_loads(self) -> int:
        return len(self.loads)


@dataclass
class ZoneMetrics:
    """Per-zone metrics for a single timestep."""
    zone_id: str
    timestep: int
    
    # Voltage metrics
    v_min: float = 1.0
    v_max: float = 1.0
    v_mean: float = 1.0
    
    # Loading metrics
    line_loading_max: float = 0.0
    trafo_loading_max: float = 0.0
    
    # Aggregated stress
    stress_score: float = 0.0
    
    # Margin (for quick classification)
    voltage_margin: float = 1.0  # Positive = safe
    thermal_margin: float = 100.0


@dataclass 
class ZoneStressResult:
    """Aggregated zone stress for a scenario."""
    zone_id: str
    n_timesteps: int
    
    # Worst-case metrics
    v_min_overall: float = 1.0
    v_max_overall: float = 1.0
    line_loading_max_overall: float = 0.0
    trafo_loading_max_overall: float = 0.0
    stress_max: float = 0.0
    stress_mean: float = 0.0
    
    # Tier label
    tier: str = "safe"
    
    # Traces (optional, for detailed analysis)
    v_min_trace: List[float] = field(default_factory=list)
    stress_trace: List[float] = field(default_factory=list)


class GridIndex:
    """
    Manages mapping between raw SimBench string IDs and internal integer indices.
    Also handles zone definitions and zone-level metric computation.
    
    Enhanced with region/feeder discovery via BFS:
    - bus_region: maps each bus to its region ID
    - line_region: maps each line to its region ID
    - trafo_region: maps each transformer to its region ID
    """
    def __init__(self):
        self.bus_map: Dict[str, int] = {}
        self.line_map: Dict[str, int] = {}
        self.trafo_map: Dict[str, int] = {}
        self.load_map: Dict[str, int] = {}
        self.sgen_map: Dict[str, int] = {}  # For RES/Gen
        self.switch_map: Dict[str, int] = {}
        
        # Zone management
        self.zones: Dict[str, ZoneDefinition] = {}
        self.bus_to_zone: Dict[int, str] = {}  # bus_idx -> zone_id
        self._zones_built = False
        
        # Region discovery (via BFS)
        self.regions: Dict[str, RegionInfo] = {}
        self.bus_region: Dict[int, str] = {}  # bus_idx -> region_id
        self.line_region: Dict[int, str] = {}  # line_idx -> region_id
        self.trafo_region: Dict[int, str] = {}  # trafo_idx -> region_id
        self._regions_built = False

    def add_bus(self, raw_id: str, new_idx: int):
        self.bus_map[raw_id] = new_idx

    def get_bus_idx(self, raw_id: str) -> int:
        return self.bus_map.get(raw_id, -1)
    
    def to_dict(self) -> Dict[str, Dict[str, int]]:
        return {
            "bus": self.bus_map,
            "line": self.line_map,
            "trafo": self.trafo_map,
            "load": self.load_map,
            "sgen": self.sgen_map,
            "switch": self.switch_map,
            "zones": {zid: {"buses": z.buses, "type": z.zone_type} 
                      for zid, z in self.zones.items()},
            "bus_to_zone": self.bus_to_zone,
        }
    
    # =========================================================================
    # ZONE BUILDING
    # =========================================================================
    
    def build_zones_from_transformers(self, net) -> Dict[str, ZoneDefinition]:
        """
        Build LV zones based on MV/LV transformer subtrees.
        
        Each MV/LV transformer defines a zone containing all LV buses
        on its downstream (LV) side.
        
        Args:
            net: Pandapower network
            
        Returns:
            Dict of zone_id -> ZoneDefinition
        """
        import pandapower.topology as top
        
        self.zones = {}
        self.bus_to_zone = {}
        
        # Get voltage levels for each bus
        bus_vn = net.bus['vn_kv'].to_dict()
        
        # Find MV/LV transformers (typically 10-20kV / 0.4kV)
        mv_lv_trafos = []
        for idx in net.trafo.index:
            hv_bus = net.trafo.at[idx, 'hv_bus']
            lv_bus = net.trafo.at[idx, 'lv_bus']
            hv_vn = bus_vn.get(hv_bus, 0)
            lv_vn = bus_vn.get(lv_bus, 0)
            
            # MV/LV transformer: HV side > 1kV, LV side <= 1kV
            if hv_vn > 1.0 and lv_vn <= 1.0:
                mv_lv_trafos.append((idx, hv_bus, lv_bus))
        
        # Build zone for each MV/LV transformer
        for trafo_idx, hv_bus, lv_bus in mv_lv_trafos:
            zone_id = f"LV_T{trafo_idx}"
            
            # Get all buses downstream of this transformer on LV side
            # Using BFS from LV bus, staying on LV voltage level
            zone_buses = self._get_downstream_buses(net, lv_bus, bus_vn, max_vn=1.0)
            
            # Get elements in this zone
            zone_lines = [i for i in net.line.index 
                          if net.line.at[i, 'from_bus'] in zone_buses 
                          or net.line.at[i, 'to_bus'] in zone_buses]
            
            zone_loads = [i for i in net.load.index 
                          if net.load.at[i, 'bus'] in zone_buses]
            
            zone = ZoneDefinition(
                zone_id=zone_id,
                zone_type='lv_area',
                transformer_id=str(trafo_idx),
                buses=list(zone_buses),
                lines=zone_lines,
                trafos=[trafo_idx],
                loads=zone_loads,
            )
            
            self.zones[zone_id] = zone
            
            # Map buses to zone
            for bus_idx in zone_buses:
                self.bus_to_zone[bus_idx] = zone_id
        
        # Create MV zone for buses not in any LV zone
        mv_buses = set(net.bus.index) - set(self.bus_to_zone.keys())
        if mv_buses:
            mv_zone = ZoneDefinition(
                zone_id="MV_MAIN",
                zone_type='mv_feeder',
                buses=list(mv_buses),
                lines=[i for i in net.line.index 
                       if net.line.at[i, 'from_bus'] in mv_buses 
                       or net.line.at[i, 'to_bus'] in mv_buses],
                loads=[i for i in net.load.index 
                       if net.load.at[i, 'bus'] in mv_buses],
            )
            self.zones["MV_MAIN"] = mv_zone
            for bus_idx in mv_buses:
                self.bus_to_zone[bus_idx] = "MV_MAIN"
        
        self._zones_built = True
        return self.zones
    
    def _get_downstream_buses(
        self, 
        net, 
        start_bus: int, 
        bus_vn: Dict[int, float],
        max_vn: float = 1.0
    ) -> Set[int]:
        """BFS to find all buses downstream of start_bus within voltage level."""
        visited = {start_bus}
        queue = [start_bus]
        
        while queue:
            bus = queue.pop(0)
            
            # Find connected buses via lines
            for line_idx in net.line.index:
                from_bus = net.line.at[line_idx, 'from_bus']
                to_bus = net.line.at[line_idx, 'to_bus']
                
                if from_bus == bus and to_bus not in visited:
                    if bus_vn.get(to_bus, 0) <= max_vn:
                        visited.add(to_bus)
                        queue.append(to_bus)
                elif to_bus == bus and from_bus not in visited:
                    if bus_vn.get(from_bus, 0) <= max_vn:
                        visited.add(from_bus)
                        queue.append(from_bus)
        
        return visited
    
    def get_zone_for_bus(self, bus_idx: int) -> Optional[str]:
        """Get zone ID for a bus."""
        return self.bus_to_zone.get(bus_idx)
    
    def get_zone_buses(self, zone_id: str) -> List[int]:
        """Get all buses in a zone."""
        if zone_id in self.zones:
            return self.zones[zone_id].buses
        return []
    
    # =========================================================================
    # REGION/FEEDER DISCOVERY VIA BFS
    # =========================================================================
    
    def discover_regions(self, net) -> Dict[str, RegionInfo]:
        """
        Discover topological regions via BFS from ext_grid/slack buses.
        
        Each connected component rooted at ext_grid becomes a region.
        This also populates bus_region, line_region, trafo_region arrays.
        
        Args:
            net: Pandapower network
            
        Returns:
            Dict of region_id -> RegionInfo
        """
        self.regions = {}
        self.bus_region = {}
        self.line_region = {}
        self.trafo_region = {}
        
        # Get voltage levels for classification
        bus_vn = net.bus['vn_kv'].to_dict()
        
        # Start from each ext_grid bus
        region_idx = 0
        visited_buses = set()
        
        for ext_idx in net.ext_grid.index:
            ext_bus = net.ext_grid.at[ext_idx, 'bus']
            if ext_bus in visited_buses:
                continue
            
            region_id = f"R{region_idx}"
            
            # BFS from ext_grid bus
            region_buses, region_lines, region_trafos, max_depth = self._bfs_from_bus(
                net, ext_bus, visited_buses
            )
            
            # Determine voltage level from root bus
            root_vn = bus_vn.get(ext_bus, 0)
            if root_vn > 100:
                vl = 'HV'
            elif root_vn > 1:
                vl = 'MV'
            else:
                vl = 'LV'
            
            region = RegionInfo(
                region_id=region_id,
                buses=list(region_buses),
                lines=region_lines,
                trafos=region_trafos,
                voltage_level=vl,
                root_bus=ext_bus,
                depth=max_depth,
            )
            
            self.regions[region_id] = region
            
            # Map elements to region
            for bus in region_buses:
                self.bus_region[bus] = region_id
            for line in region_lines:
                self.line_region[line] = region_id
            for trafo in region_trafos:
                self.trafo_region[trafo] = region_id
            
            visited_buses.update(region_buses)
            region_idx += 1
        
        # Handle orphan buses (not connected to any ext_grid)
        orphan_buses = set(net.bus.index) - visited_buses
        if orphan_buses:
            region_id = "ORPHAN"
            orphan_lines = [
                i for i in net.line.index 
                if net.line.at[i, 'from_bus'] in orphan_buses 
                or net.line.at[i, 'to_bus'] in orphan_buses
            ]
            orphan_trafos = [
                i for i in net.trafo.index
                if net.trafo.at[i, 'hv_bus'] in orphan_buses
                or net.trafo.at[i, 'lv_bus'] in orphan_buses
            ]
            
            region = RegionInfo(
                region_id=region_id,
                buses=list(orphan_buses),
                lines=orphan_lines,
                trafos=orphan_trafos,
                voltage_level='ORPHAN',
            )
            self.regions[region_id] = region
            
            for bus in orphan_buses:
                self.bus_region[bus] = region_id
            for line in orphan_lines:
                self.line_region[line] = region_id
            for trafo in orphan_trafos:
                self.trafo_region[trafo] = region_id
        
        self._regions_built = True
        return self.regions
    
    def _bfs_from_bus(
        self,
        net,
        start_bus: int,
        already_visited: Set[int],
    ) -> Tuple[Set[int], List[int], List[int], int]:
        """
        BFS from a starting bus to discover connected component.
        
        Returns:
            Tuple of (buses, lines, trafos, max_depth)
        """
        visited = {start_bus}
        queue = [(start_bus, 0)]  # (bus, depth)
        lines_found = set()
        trafos_found = set()
        max_depth = 0
        
        while queue:
            bus, depth = queue.pop(0)
            max_depth = max(max_depth, depth)
            
            # Find connected buses via lines
            for line_idx in net.line.index:
                from_bus = net.line.at[line_idx, 'from_bus']
                to_bus = net.line.at[line_idx, 'to_bus']
                
                if from_bus == bus or to_bus == bus:
                    lines_found.add(line_idx)
                    
                neighbor = to_bus if from_bus == bus else from_bus
                if neighbor not in visited and neighbor not in already_visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
            
            # Find connected buses via transformers
            for trafo_idx in net.trafo.index:
                hv_bus = net.trafo.at[trafo_idx, 'hv_bus']
                lv_bus = net.trafo.at[trafo_idx, 'lv_bus']
                
                if hv_bus == bus or lv_bus == bus:
                    trafos_found.add(trafo_idx)
                    
                neighbor = lv_bus if hv_bus == bus else hv_bus
                if neighbor not in visited and neighbor not in already_visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        
        return visited, list(lines_found), list(trafos_found), max_depth
    
    def discover_feeders(self, net) -> Dict[str, RegionInfo]:
        """
        Discover MV feeders starting from MV busbars.
        
        A feeder is a branch of the MV network from a busbar to leaves.
        Useful for understanding network structure and vulnerability.
        
        Args:
            net: Pandapower network
            
        Returns:
            Dict of feeder_id -> RegionInfo
        """
        feeders = {}
        bus_vn = net.bus['vn_kv'].to_dict()
        
        # Find MV busbars (buses with multiple line connections at MV level)
        mv_buses = [b for b, vn in bus_vn.items() if 1.0 < vn <= 35.0]
        
        # Count connections per MV bus
        bus_connections = defaultdict(int)
        for line_idx in net.line.index:
            from_bus = net.line.at[line_idx, 'from_bus']
            to_bus = net.line.at[line_idx, 'to_bus']
            if from_bus in mv_buses:
                bus_connections[from_bus] += 1
            if to_bus in mv_buses:
                bus_connections[to_bus] += 1
        
        # Busbars have 3+ connections
        busbars = [b for b, c in bus_connections.items() if c >= 3]
        
        if not busbars:
            return feeders
        
        # For each busbar, trace feeders
        feeder_idx = 0
        assigned_buses = set(busbars)
        
        for busbar in busbars:
            # Find lines connected to this busbar
            connected_lines = [
                i for i in net.line.index
                if (net.line.at[i, 'from_bus'] == busbar 
                    or net.line.at[i, 'to_bus'] == busbar)
                and net.line.at[i, 'from_bus'] in mv_buses
                and net.line.at[i, 'to_bus'] in mv_buses
            ]
            
            for line_idx in connected_lines:
                from_bus = net.line.at[line_idx, 'from_bus']
                to_bus = net.line.at[line_idx, 'to_bus']
                start_bus = to_bus if from_bus == busbar else from_bus
                
                if start_bus in assigned_buses:
                    continue
                
                # Trace feeder from start_bus
                feeder_buses, feeder_lines, _, depth = self._bfs_from_bus(
                    net, start_bus, assigned_buses
                )
                
                if feeder_buses:
                    feeder_id = f"F{feeder_idx}"
                    feeder = RegionInfo(
                        region_id=feeder_id,
                        buses=list(feeder_buses),
                        lines=feeder_lines + [line_idx],
                        voltage_level='MV',
                        root_bus=busbar,
                        depth=depth,
                    )
                    feeders[feeder_id] = feeder
                    assigned_buses.update(feeder_buses)
                    feeder_idx += 1
        
        return feeders
    
    def get_region_for_bus(self, bus_idx: int) -> Optional[str]:
        """Get region ID for a bus."""
        return self.bus_region.get(bus_idx)
    
    def get_region_for_line(self, line_idx: int) -> Optional[str]:
        """Get region ID for a line."""
        return self.line_region.get(line_idx)
    
    def get_region_for_trafo(self, trafo_idx: int) -> Optional[str]:
        """Get region ID for a transformer."""
        return self.trafo_region.get(trafo_idx)
    
    # =========================================================================
    # ZONE-LEVEL METRIC COMPUTATION
    # =========================================================================
    
    def compute_zone_metrics(
        self,
        net,
        timestep: int,
        stress_config = None,
    ) -> Dict[str, ZoneMetrics]:
        """
        Compute per-zone metrics from current PF results.
        
        Must be called after runpp() has been executed.
        
        Args:
            net: Pandapower network with res_bus populated
            timestep: Current timestep index
            stress_config: StressConfig for limits (optional)
            
        Returns:
            Dict of zone_id -> ZoneMetrics
        """
        if not self._zones_built:
            self.build_zones_from_transformers(net)
        
        # Default limits if no config
        v_min_limit = 0.95 if stress_config is None else stress_config.v_min_limit
        v_max_limit = 1.05 if stress_config is None else stress_config.v_max_limit
        line_limit = 100.0 if stress_config is None else stress_config.line_loading_limit
        
        zone_metrics = {}
        
        for zone_id, zone in self.zones.items():
            if not zone.buses:
                continue
            
            # Voltage metrics
            zone_v = net.res_bus.loc[zone.buses, 'vm_pu']
            v_min = zone_v.min()
            v_max = zone_v.max()
            v_mean = zone_v.mean()
            
            # Loading metrics
            if zone.lines:
                line_loading = net.res_line.loc[zone.lines, 'loading_percent'].max()
            else:
                line_loading = 0.0
            
            if zone.trafos:
                trafo_loading = net.res_trafo.loc[zone.trafos, 'loading_percent'].max()
            else:
                trafo_loading = 0.0
            
            # Margins
            voltage_margin = min(v_min - v_min_limit, v_max_limit - v_max)
            thermal_margin = line_limit - max(line_loading, trafo_loading)
            
            # Simple stress score (can be enhanced with full PI-style)
            stress = 0.0
            if voltage_margin < 0:
                stress += abs(voltage_margin) / 0.01  # 1% = 1 unit
            if thermal_margin < 0:
                stress += abs(thermal_margin) / 5.0   # 5% = 1 unit
            
            zone_metrics[zone_id] = ZoneMetrics(
                zone_id=zone_id,
                timestep=timestep,
                v_min=v_min,
                v_max=v_max,
                v_mean=v_mean,
                line_loading_max=line_loading,
                trafo_loading_max=trafo_loading,
                stress_score=stress,
                voltage_margin=voltage_margin,
                thermal_margin=thermal_margin,
            )
        
        return zone_metrics
    
    def aggregate_zone_stress(
        self,
        zone_metrics_list: List[Dict[str, ZoneMetrics]],
    ) -> Dict[str, ZoneStressResult]:
        """
        Aggregate zone metrics across timesteps into zone stress results.
        
        Args:
            zone_metrics_list: List of per-timestep zone metrics dicts
            
        Returns:
            Dict of zone_id -> ZoneStressResult
        """
        if not zone_metrics_list:
            return {}
        
        # Group by zone
        zone_data = defaultdict(list)
        for timestep_metrics in zone_metrics_list:
            for zone_id, metrics in timestep_metrics.items():
                zone_data[zone_id].append(metrics)
        
        results = {}
        for zone_id, metrics_list in zone_data.items():
            n = len(metrics_list)
            
            v_min_trace = [m.v_min for m in metrics_list]
            stress_trace = [m.stress_score for m in metrics_list]
            
            v_min_overall = min(v_min_trace)
            v_max_overall = max(m.v_max for m in metrics_list)
            line_max = max(m.line_loading_max for m in metrics_list)
            trafo_max = max(m.trafo_loading_max for m in metrics_list)
            stress_max = max(stress_trace)
            stress_mean = sum(stress_trace) / n
            
            # Classify tier
            if stress_max >= 2.0:
                tier = "violation"
            elif stress_max >= 0.5:
                tier = "near"
            else:
                tier = "safe"
            
            results[zone_id] = ZoneStressResult(
                zone_id=zone_id,
                n_timesteps=n,
                v_min_overall=v_min_overall,
                v_max_overall=v_max_overall,
                line_loading_max_overall=line_max,
                trafo_loading_max_overall=trafo_max,
                stress_max=stress_max,
                stress_mean=stress_mean,
                tier=tier,
                v_min_trace=v_min_trace,
                stress_trace=stress_trace,
            )
        
        return results


def build_zone_stress_heatmap_data(
    zone_results: Dict[str, ZoneStressResult],
) -> pd.DataFrame:
    """
    Build DataFrame suitable for heatmap visualization of zone stress.
    
    Args:
        zone_results: Dict of zone_id -> ZoneStressResult
        
    Returns:
        DataFrame with columns: zone_id, stress_max, tier, v_min, thermal_max
    """
    rows = []
    for zone_id, result in zone_results.items():
        rows.append({
            "zone_id": zone_id,
            "stress_max": result.stress_max,
            "stress_mean": result.stress_mean,
            "tier": result.tier,
            "v_min": result.v_min_overall,
            "line_loading_max": result.line_loading_max_overall,
            "trafo_loading_max": result.trafo_loading_max_overall,
            "n_timesteps": result.n_timesteps,
        })
    
    return pd.DataFrame(rows)
