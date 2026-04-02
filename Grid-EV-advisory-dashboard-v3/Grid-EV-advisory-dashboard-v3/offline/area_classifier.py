"""
Area-Type Classifier
====================
Classifies network buses by area type based on SimBench load profiles.

SimBench Profile Codes:
- H0-A through H0-L: Household/Residential loads
- L1-A, L2-A: Agricultural loads  
- G1-A through G6-A: Commercial/Industrial loads
  - G1: Small commercial (shops)
  - G2: Medium commercial
  - G3: Large commercial
  - G4: Industrial (light)
  - G5: Industrial (medium)
  - G6: Industrial (heavy)

Usage:
    from offline.area_classifier import AreaClassifier
    
    classifier = AreaClassifier(net)
    bus_types = classifier.classify_all_buses()
    clusters = classifier.cluster_by_area_type()
"""

import pandas as pd
import numpy as np
import pandapower as pp
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set
from pathlib import Path
from enum import Enum
import json


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class AreaType(Enum):
    """Area type classification."""
    RESIDENTIAL = 'residential'
    AGRICULTURAL = 'agricultural'
    COMMERCIAL = 'commercial'
    INDUSTRIAL = 'industrial'
    MIXED = 'mixed'
    UNKNOWN = 'unknown'


class LoadType(Enum):
    """Load type classification."""
    HOUSEHOLD = 'household'
    AGRICULTURAL = 'agricultural'
    COMMERCIAL_SMALL = 'commercial_small'
    COMMERCIAL_MEDIUM = 'commercial_medium'
    COMMERCIAL_LARGE = 'commercial_large'
    INDUSTRIAL_LIGHT = 'industrial_light'
    INDUSTRIAL_MEDIUM = 'industrial_medium'
    INDUSTRIAL_HEAVY = 'industrial_heavy'
    UNKNOWN = 'unknown'


# Profile code mappings
PROFILE_TO_LOAD_TYPE = {
    # Household profiles (H0)
    'H0': LoadType.HOUSEHOLD,
    'H0-A': LoadType.HOUSEHOLD,
    'H0-B': LoadType.HOUSEHOLD,
    'H0-C': LoadType.HOUSEHOLD,
    'H0-G': LoadType.HOUSEHOLD,
    'H0-L': LoadType.HOUSEHOLD,
    
    # Agricultural profiles
    'L1': LoadType.AGRICULTURAL,
    'L1-A': LoadType.AGRICULTURAL,
    'L2': LoadType.AGRICULTURAL,
    'L2-A': LoadType.AGRICULTURAL,
    
    # Commercial profiles (G1-G3)
    'G1': LoadType.COMMERCIAL_SMALL,
    'G1-A': LoadType.COMMERCIAL_SMALL,
    'G1-B': LoadType.COMMERCIAL_SMALL,
    'G1-C': LoadType.COMMERCIAL_SMALL,
    'G2': LoadType.COMMERCIAL_MEDIUM,
    'G2-A': LoadType.COMMERCIAL_MEDIUM,
    'G3': LoadType.COMMERCIAL_LARGE,
    'G3-A': LoadType.COMMERCIAL_LARGE,
    
    # Industrial profiles (G4-G6)
    'G4': LoadType.INDUSTRIAL_LIGHT,
    'G4-A': LoadType.INDUSTRIAL_LIGHT,
    'G5': LoadType.INDUSTRIAL_MEDIUM,
    'G5-A': LoadType.INDUSTRIAL_MEDIUM,
    'G6': LoadType.INDUSTRIAL_HEAVY,
    'G6-A': LoadType.INDUSTRIAL_HEAVY,
}

LOAD_TYPE_TO_AREA = {
    LoadType.HOUSEHOLD: AreaType.RESIDENTIAL,
    LoadType.AGRICULTURAL: AreaType.AGRICULTURAL,
    LoadType.COMMERCIAL_SMALL: AreaType.COMMERCIAL,
    LoadType.COMMERCIAL_MEDIUM: AreaType.COMMERCIAL,
    LoadType.COMMERCIAL_LARGE: AreaType.COMMERCIAL,
    LoadType.INDUSTRIAL_LIGHT: AreaType.INDUSTRIAL,
    LoadType.INDUSTRIAL_MEDIUM: AreaType.INDUSTRIAL,
    LoadType.INDUSTRIAL_HEAVY: AreaType.INDUSTRIAL,
    LoadType.UNKNOWN: AreaType.UNKNOWN,
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class BusAreaInfo:
    """Area classification for a single bus."""
    bus_id: int
    bus_name: str
    area_type: AreaType
    load_types: List[LoadType]
    profile_codes: List[str]
    total_load_kw: float
    n_loads: int
    dominant_type: LoadType
    confidence: float  # 0-1, higher = more confident

    
@dataclass 
class AreaCluster:
    """Cluster of buses with similar area type."""
    cluster_id: str
    area_type: AreaType
    bus_ids: List[int]
    total_load_kw: float
    avg_load_kw: float
    n_buses: int
    load_type_distribution: Dict[str, float]  # Percentage of each load type


# =============================================================================
# AREA CLASSIFIER
# =============================================================================

class AreaClassifier:
    """
    Classifies network buses by area type using SimBench load profiles.
    """
    
    def __init__(
        self,
        net: pp.pandapowerNet,
        profile_column: str = 'profile',
    ):
        """
        Initialize classifier.
        
        Args:
            net: Pandapower network with load data
            profile_column: Column name in net.load containing profile codes
        """
        self.net = net
        self.profile_column = profile_column
        
        # Results
        self.bus_info: Dict[int, BusAreaInfo] = {}
        self.area_clusters: Dict[str, AreaCluster] = {}
        
        # Check if profile column exists
        self.has_profiles = profile_column in net.load.columns
        
    def _parse_profile_code(self, profile: str) -> LoadType:
        """Parse a profile code to LoadType."""
        if pd.isna(profile) or not profile:
            return LoadType.UNKNOWN
        
        profile = str(profile).strip()
        
        # Direct lookup
        if profile in PROFILE_TO_LOAD_TYPE:
            return PROFILE_TO_LOAD_TYPE[profile]
        
        # Try prefix match (e.g., 'H0-X' -> H0)
        for prefix in ['H0', 'L1', 'L2', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6']:
            if profile.startswith(prefix):
                return PROFILE_TO_LOAD_TYPE.get(prefix, LoadType.UNKNOWN)
        
        return LoadType.UNKNOWN
    
    def _determine_dominant_type(
        self,
        load_types: List[LoadType],
        load_powers: List[float],
    ) -> Tuple[LoadType, float]:
        """
        Determine dominant load type weighted by power.
        
        Returns:
            Tuple of (dominant LoadType, confidence 0-1)
        """
        if not load_types:
            return LoadType.UNKNOWN, 0.0
        
        # Weight by power
        type_power: Dict[LoadType, float] = {}
        total_power = sum(load_powers)
        
        for lt, power in zip(load_types, load_powers):
            type_power[lt] = type_power.get(lt, 0) + power
        
        # Find dominant
        dominant = max(type_power, key=type_power.get)
        confidence = type_power[dominant] / total_power if total_power > 0 else 0.0
        
        return dominant, confidence
    
    def classify_bus(self, bus_id: int) -> BusAreaInfo:
        """Classify a single bus."""
        net = self.net
        
        # Get bus info
        bus_name = net.bus.at[bus_id, 'name'] if bus_id in net.bus.index else f'bus_{bus_id}'
        
        # Get loads at this bus
        bus_loads = net.load[net.load.bus == bus_id]
        
        if bus_loads.empty:
            return BusAreaInfo(
                bus_id=bus_id,
                bus_name=bus_name,
                area_type=AreaType.UNKNOWN,
                load_types=[],
                profile_codes=[],
                total_load_kw=0.0,
                n_loads=0,
                dominant_type=LoadType.UNKNOWN,
                confidence=0.0,
            )
        
        # Parse profiles
        profile_codes = []
        load_types = []
        load_powers = []
        
        for idx, load_row in bus_loads.iterrows():
            if self.has_profiles:
                profile = load_row.get(self.profile_column, '')
                profile_codes.append(str(profile))
                load_types.append(self._parse_profile_code(profile))
            else:
                profile_codes.append('')
                load_types.append(LoadType.UNKNOWN)
            
            # Get power (p_mw to kW)
            p_mw = load_row.get('p_mw', 0) or 0
            load_powers.append(p_mw * 1000)
        
        # Determine dominant type
        dominant_type, confidence = self._determine_dominant_type(load_types, load_powers)
        
        # Determine area type
        area_type = LOAD_TYPE_TO_AREA.get(dominant_type, AreaType.UNKNOWN)
        
        # Check for mixed
        unique_areas = set(LOAD_TYPE_TO_AREA.get(lt, AreaType.UNKNOWN) for lt in load_types)
        unique_areas.discard(AreaType.UNKNOWN)
        if len(unique_areas) > 1:
            area_type = AreaType.MIXED
        
        return BusAreaInfo(
            bus_id=bus_id,
            bus_name=bus_name,
            area_type=area_type,
            load_types=load_types,
            profile_codes=profile_codes,
            total_load_kw=sum(load_powers),
            n_loads=len(bus_loads),
            dominant_type=dominant_type,
            confidence=confidence,
        )
    
    def classify_all_buses(
        self,
        bus_ids: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> Dict[int, BusAreaInfo]:
        """
        Classify all buses.
        
        Args:
            bus_ids: Optional list of buses (default: all load buses)
            verbose: Print progress
            
        Returns:
            Dictionary mapping bus_id to BusAreaInfo
        """
        net = self.net
        
        if bus_ids is None:
            bus_ids = net.load.bus.unique().tolist()
        
        if verbose:
            print(f"Classifying {len(bus_ids)} buses by area type...")
        
        for bus_id in bus_ids:
            self.bus_info[bus_id] = self.classify_bus(bus_id)
        
        if verbose:
            self._print_summary()
        
        return self.bus_info
    
    def _print_summary(self):
        """Print classification summary."""
        if not self.bus_info:
            return
        
        area_counts = {}
        for info in self.bus_info.values():
            area = info.area_type.value
            area_counts[area] = area_counts.get(area, 0) + 1
        
        print()
        print("=" * 50)
        print("AREA CLASSIFICATION SUMMARY")
        print("=" * 50)
        print(f"  Total buses classified: {len(self.bus_info)}")
        print()
        for area, count in sorted(area_counts.items()):
            pct = count / len(self.bus_info) * 100
            print(f"  {area.upper():15} {count:4d} buses ({pct:.1f}%)")
        print("=" * 50)
    
    def cluster_by_area_type(self) -> Dict[str, AreaCluster]:
        """
        Group buses into clusters by area type.
        
        Returns:
            Dictionary of area clusters
        """
        if not self.bus_info:
            self.classify_all_buses(verbose=False)
        
        # Group by area type
        area_buses: Dict[AreaType, List[BusAreaInfo]] = {}
        for info in self.bus_info.values():
            if info.area_type not in area_buses:
                area_buses[info.area_type] = []
            area_buses[info.area_type].append(info)
        
        # Create clusters
        for area_type, infos in area_buses.items():
            cluster_id = f"cluster_{area_type.value}"
            
            # Calculate load type distribution
            load_type_counts: Dict[str, int] = {}
            total = 0
            for info in infos:
                for lt in info.load_types:
                    load_type_counts[lt.value] = load_type_counts.get(lt.value, 0) + 1
                    total += 1
            
            load_type_dist = {k: v / total for k, v in load_type_counts.items()} if total > 0 else {}
            
            total_load = sum(info.total_load_kw for info in infos)
            
            self.area_clusters[cluster_id] = AreaCluster(
                cluster_id=cluster_id,
                area_type=area_type,
                bus_ids=[info.bus_id for info in infos],
                total_load_kw=total_load,
                avg_load_kw=total_load / len(infos) if infos else 0,
                n_buses=len(infos),
                load_type_distribution=load_type_dist,
            )
        
        return self.area_clusters
    
    def get_cluster_assignments(self) -> Dict[int, str]:
        """
        Get mapping of bus_id to cluster_id for integration with VulnerabilityScanner.
        
        Returns:
            Dict mapping bus_id to cluster_id string
        """
        if not self.bus_info:
            self.classify_all_buses(verbose=False)
        
        return {
            bus_id: f"cluster_{info.area_type.value}"
            for bus_id, info in self.bus_info.items()
        }
    
    def get_classification_dataframe(self) -> pd.DataFrame:
        """Export results as DataFrame."""
        if not self.bus_info:
            return pd.DataFrame()
        
        data = []
        for bus_id, info in self.bus_info.items():
            data.append({
                'bus_id': info.bus_id,
                'bus_name': info.bus_name,
                'area_type': info.area_type.value,
                'dominant_load_type': info.dominant_type.value,
                'profile_codes': ';'.join(info.profile_codes),
                'total_load_kw': info.total_load_kw,
                'n_loads': info.n_loads,
                'confidence': info.confidence,
            })
        
        return pd.DataFrame(data)
    
    def export_classification(
        self,
        output_path: str,
        format: str = 'json',
    ) -> str:
        """Export classification to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json':
            report = {
                'summary': {
                    area.value: len([i for i in self.bus_info.values() if i.area_type == area])
                    for area in AreaType
                },
                'buses': [
                    {
                        'bus_id': info.bus_id,
                        'bus_name': info.bus_name,
                        'area_type': info.area_type.value,
                        'dominant_type': info.dominant_type.value,
                        'confidence': info.confidence,
                        'total_load_kw': info.total_load_kw,
                    }
                    for info in self.bus_info.values()
                ],
                'clusters': [
                    {
                        'cluster_id': cluster.cluster_id,
                        'area_type': cluster.area_type.value,
                        'n_buses': cluster.n_buses,
                        'total_load_kw': cluster.total_load_kw,
                    }
                    for cluster in self.area_clusters.values()
                ],
            }
            
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        elif format == 'csv':
            df = self.get_classification_dataframe()
            df.to_csv(output_path, index=False)
        
        return str(output_path)


# =============================================================================
# QUICK CLASSIFY FUNCTION
# =============================================================================

def quick_classify_network(
    net: pp.pandapowerNet,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Quick wrapper to classify a network and return DataFrame.
    
    Usage:
        import pandapower as pp
        net = pp.from_json("network.json")
        df = quick_classify_network(net)
    """
    classifier = AreaClassifier(net)
    classifier.classify_all_buses(verbose=verbose)
    return classifier.get_classification_dataframe()
