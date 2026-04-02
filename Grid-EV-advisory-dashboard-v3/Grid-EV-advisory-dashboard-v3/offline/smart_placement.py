"""
Headroom-Aware EV Placement
===========================
Integrates vulnerability scanning, area classification, and vehicle estimation
for intelligent EV load placement on the grid.

This module combines:
1. VulnerabilityScanner - per-bus headroom capacity
2. AreaClassifier - residential/commercial/industrial areas
3. CarEstimator - vehicle class estimation

Usage:
    from offline.smart_placement import SmartPlacement
    
    # Initialize
    placement = SmartPlacement(net)
    placement.analyze_network(verbose=True)
    
    # Get smart placement recommendations
    placements = placement.recommend_placements(n_evs=50, avg_power_kw=7.0)
    
    # Export report
    placement.export_report("output/smart_placement.json")
"""

import pandas as pd
import numpy as np
import pandapower as pp
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json

from offline.vulnerability_scanner import VulnerabilityScanner, BusHeadroom
from offline.area_classifier import AreaClassifier, AreaType, BusAreaInfo


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class PlacementRecommendation:
    """EV placement recommendation for a bus."""
    bus_id: int
    bus_name: str
    area_type: str
    headroom_kw: float
    max_evs_7kw: int
    max_evs_11kw: int
    recommended_evs: int
    utilization_pct: float  # How much of headroom is used
    priority_rank: int


@dataclass
class ClusterPlacement:
    """Placement recommendations for an area cluster."""
    cluster_id: str
    area_type: str
    total_headroom_kw: float
    total_evs_capacity: int
    recommended_evs: int
    bus_placements: List[PlacementRecommendation]


@dataclass
class NetworkPlacementPlan:
    """Full network EV placement plan."""
    total_headroom_kw: float
    max_evs_capacity: int
    planned_evs: int
    avg_power_kw: float
    utilization_pct: float
    cluster_plans: Dict[str, ClusterPlacement]
    bus_placements: Dict[int, PlacementRecommendation]


# =============================================================================
# SMART PLACEMENT ENGINE
# =============================================================================

class SmartPlacement:
    """
    Intelligent EV placement considering grid headroom and area types.
    """
    
    def __init__(
        self,
        net: pp.pandapowerNet,
        v_limit: float = 0.95,
        loading_limit: float = 100.0,
    ):
        """
        Initialize smart placement engine.
        
        Args:
            net: Pandapower network
            v_limit: Minimum voltage threshold (p.u.)
            loading_limit: Maximum loading threshold (%)
        """
        self.net = net
        self.v_limit = v_limit
        self.loading_limit = loading_limit
        
        # Component modules
        self.scanner = VulnerabilityScanner(net, v_min_limit=v_limit, loading_limit=loading_limit)
        self.classifier = AreaClassifier(net)
        
        # Results
        self.headroom_map: Dict[int, BusHeadroom] = {}
        self.area_map: Dict[int, BusAreaInfo] = {}
        self.analysis_complete = False
        
    def analyze_network(
        self,
        bus_ids: Optional[List[int]] = None,
        max_headroom_kw: float = 100.0,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run full network analysis (headroom + area classification).
        
        Args:
            bus_ids: Optional list of buses (default: all load buses)
            max_headroom_kw: Maximum headroom to test
            verbose: Print progress
            
        Returns:
            Tuple of (headroom DataFrame, classification DataFrame)
        """
        if verbose:
            print("=" * 60)
            print("SMART EV PLACEMENT ANALYSIS")
            print("=" * 60)
            print()
        
        # Run vulnerability scan
        self.headroom_map = self.scanner.scan_all_buses(
            bus_ids=bus_ids,
            max_kw=max_headroom_kw,
            verbose=verbose,
        )
        
        if verbose:
            print()
        
        # Run area classification
        self.area_map = self.classifier.classify_all_buses(
            bus_ids=list(self.headroom_map.keys()),
            verbose=verbose,
        )
        
        self.analysis_complete = True
        
        df_headroom = self.scanner.get_headroom_dataframe()
        df_areas = self.classifier.get_classification_dataframe()
        
        return df_headroom, df_areas
    
    def get_combined_analysis(self) -> pd.DataFrame:
        """
        Get combined headroom + area analysis as DataFrame.
        """
        if not self.analysis_complete:
            self.analyze_network(verbose=False)
        
        df_headroom = self.scanner.get_headroom_dataframe()
        df_areas = self.classifier.get_classification_dataframe()
        
        # Merge
        df = df_headroom.merge(
            df_areas[['bus_id', 'area_type', 'dominant_load_type', 'confidence']],
            on='bus_id',
            how='left',
        )
        
        # Add calculated fields
        df['max_evs_7kw'] = (df['max_injection_kw'] / 7).astype(int)
        df['max_evs_11kw'] = (df['max_injection_kw'] / 11).astype(int)
        
        return df
    
    def recommend_placements(
        self,
        n_evs: int,
        avg_power_kw: float = 7.0,
        area_preferences: Optional[Dict[str, float]] = None,
        max_utilization: float = 0.8,
    ) -> NetworkPlacementPlan:
        """
        Generate EV placement recommendations.
        
        Args:
            n_evs: Number of EVs to place
            avg_power_kw: Average EV charging power
            area_preferences: Optional weights for area types
            max_utilization: Maximum headroom utilization (0-1)
            
        Returns:
            NetworkPlacementPlan with recommendations
        """
        if not self.analysis_complete:
            self.analyze_network(verbose=False)
        
        # Default preferences (residential preferred)
        if area_preferences is None:
            area_preferences = {
                'residential': 1.0,
                'commercial': 0.7,
                'agricultural': 0.5,
                'industrial': 0.3,
                'mixed': 0.8,
                'unknown': 0.4,
            }
        
        # Calculate placement capacity per bus
        bus_capacity = []
        for bus_id in self.headroom_map:
            headroom = self.headroom_map[bus_id]
            area_info = self.area_map.get(bus_id)
            
            area_type = area_info.area_type.value if area_info else 'unknown'
            area_weight = area_preferences.get(area_type, 0.5)
            
            # Max EVs with utilization limit
            safe_headroom = headroom.max_injection_kw * max_utilization
            max_evs = int(safe_headroom / avg_power_kw)
            
            # Priority score (headroom * area_weight)
            priority = headroom.max_injection_kw * area_weight
            
            bus_capacity.append({
                'bus_id': bus_id,
                'bus_name': headroom.bus_name,
                'area_type': area_type,
                'headroom_kw': headroom.max_injection_kw,
                'max_evs': max_evs,
                'priority': priority,
            })
        
        # Sort by priority (highest first)
        bus_capacity.sort(key=lambda x: x['priority'], reverse=True)
        
        # Allocate EVs
        evs_remaining = n_evs
        bus_placements: Dict[int, PlacementRecommendation] = {}
        
        for i, bus in enumerate(bus_capacity):
            if evs_remaining <= 0:
                evs_to_place = 0
            else:
                evs_to_place = min(bus['max_evs'], evs_remaining)
                evs_remaining -= evs_to_place
            
            power_used = evs_to_place * avg_power_kw
            utilization = power_used / bus['headroom_kw'] if bus['headroom_kw'] > 0 else 0
            
            rec = PlacementRecommendation(
                bus_id=bus['bus_id'],
                bus_name=bus['bus_name'],
                area_type=bus['area_type'],
                headroom_kw=bus['headroom_kw'],
                max_evs_7kw=int(bus['headroom_kw'] / 7),
                max_evs_11kw=int(bus['headroom_kw'] / 11),
                recommended_evs=evs_to_place,
                utilization_pct=utilization * 100,
                priority_rank=i + 1,
            )
            bus_placements[bus['bus_id']] = rec
        
        # Group by cluster
        cluster_plans: Dict[str, ClusterPlacement] = {}
        cluster_buses: Dict[str, List[PlacementRecommendation]] = {}
        
        for bus_id, rec in bus_placements.items():
            cluster_id = f"cluster_{rec.area_type}"
            if cluster_id not in cluster_buses:
                cluster_buses[cluster_id] = []
            cluster_buses[cluster_id].append(rec)
        
        for cluster_id, recs in cluster_buses.items():
            total_headroom = sum(r.headroom_kw for r in recs)
            total_evs = sum(r.recommended_evs for r in recs)
            
            cluster_plans[cluster_id] = ClusterPlacement(
                cluster_id=cluster_id,
                area_type=recs[0].area_type if recs else 'unknown',
                total_headroom_kw=total_headroom,
                total_evs_capacity=sum(r.max_evs_7kw for r in recs),
                recommended_evs=total_evs,
                bus_placements=recs,
            )
        
        # Create plan
        total_headroom = sum(h.max_injection_kw for h in self.headroom_map.values())
        planned_evs = n_evs - evs_remaining
        
        return NetworkPlacementPlan(
            total_headroom_kw=total_headroom,
            max_evs_capacity=int(total_headroom / avg_power_kw),
            planned_evs=planned_evs,
            avg_power_kw=avg_power_kw,
            utilization_pct=(planned_evs * avg_power_kw) / total_headroom * 100 if total_headroom > 0 else 0,
            cluster_plans=cluster_plans,
            bus_placements=bus_placements,
        )
    
    def export_report(
        self,
        output_path: str,
        n_evs: int = 50,
        avg_power_kw: float = 7.0,
    ) -> str:
        """
        Export full analysis and placement report.
        
        Args:
            output_path: Output file path
            n_evs: Number of EVs for placement plan
            avg_power_kw: Average EV power
            
        Returns:
            Path to exported file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Get placement plan
        plan = self.recommend_placements(n_evs, avg_power_kw)
        
        report = {
            'metadata': {
                'v_limit': self.v_limit,
                'loading_limit': self.loading_limit,
                'n_buses_analyzed': len(self.headroom_map),
            },
            'network_summary': {
                'total_headroom_kw': plan.total_headroom_kw,
                'max_ev_capacity': plan.max_evs_capacity,
                'planned_evs': plan.planned_evs,
                'avg_power_kw': plan.avg_power_kw,
                'utilization_pct': plan.utilization_pct,
            },
            'cluster_summary': {
                cluster_id: {
                    'area_type': cluster.area_type,
                    'total_headroom_kw': cluster.total_headroom_kw,
                    'total_ev_capacity': cluster.total_evs_capacity,
                    'recommended_evs': cluster.recommended_evs,
                    'n_buses': len(cluster.bus_placements),
                }
                for cluster_id, cluster in plan.cluster_plans.items()
            },
            'bus_placements': [
                {
                    'bus_id': rec.bus_id,
                    'bus_name': rec.bus_name,
                    'area_type': rec.area_type,
                    'headroom_kw': rec.headroom_kw,
                    'recommended_evs': rec.recommended_evs,
                    'utilization_pct': rec.utilization_pct,
                    'priority_rank': rec.priority_rank,
                }
                for rec in sorted(plan.bus_placements.values(), key=lambda x: x.priority_rank)
                if rec.recommended_evs > 0
            ],
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        return str(output_path)
    
    def get_placement_matrix(
        self,
        avg_power_kw: float = 7.0,
    ) -> Dict[int, int]:
        """
        Get simple bus_id -> max_evs mapping for scenario factory integration.
        
        Returns:
            Dictionary mapping bus_id to maximum number of EVs
        """
        if not self.analysis_complete:
            self.analyze_network(verbose=False)
        
        return {
            bus_id: int(headroom.max_injection_kw * 0.8 / avg_power_kw)
            for bus_id, headroom in self.headroom_map.items()
        }


# =============================================================================
# QUICK ANALYSIS FUNCTION
# =============================================================================

def quick_smart_placement(
    net: pp.pandapowerNet,
    n_evs: int = 50,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Quick wrapper for smart placement analysis.
    
    Usage:
        import pandapower as pp
        net = pp.from_json("network.json")
        df = quick_smart_placement(net, n_evs=100)
    """
    placement = SmartPlacement(net)
    placement.analyze_network(verbose=verbose)
    plan = placement.recommend_placements(n_evs)
    
    # Convert to DataFrame
    data = [
        {
            'bus_id': rec.bus_id,
            'bus_name': rec.bus_name,
            'area_type': rec.area_type,
            'headroom_kw': rec.headroom_kw,
            'recommended_evs': rec.recommended_evs,
            'priority_rank': rec.priority_rank,
        }
        for rec in plan.bus_placements.values()
        if rec.recommended_evs > 0
    ]
    
    df = pd.DataFrame(data)
    df = df.sort_values('priority_rank')
    return df
