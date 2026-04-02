"""
Car Type Estimator
==================
Estimates vehicle class from ACN session metadata (WhPerMile efficiency).

ACN Data provides WhPerMile values that correlate to vehicle classes:
- 200-250 Wh/mi: Efficient (Tesla Model 3, Hyundai Ioniq 5, Kia EV6)
- 251-350 Wh/mi: Standard (Chevy Bolt, Nissan Leaf, VW ID.4)
- 351-450 Wh/mi: Large (Tesla Model Y, Ford Mach-E, Rivian)
- 451-600+ Wh/mi: Heavy (Trucks, SUVs, older EVs)

Usage:
    from offline.acn.car_estimator import CarEstimator, estimate_session_vehicle
    
    estimator = CarEstimator()
    session = {...}  # ACN session dict
    vehicle = estimator.estimate_from_session(session)
    print(f"Vehicle class: {vehicle.vehicle_class}")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import json
from pathlib import Path
import numpy as np


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class VehicleClass(Enum):
    """EV vehicle class based on efficiency."""
    EFFICIENT = 'efficient'       # 200-250 Wh/mi
    STANDARD = 'standard'         # 251-350 Wh/mi
    LARGE = 'large'               # 351-450 Wh/mi
    HEAVY = 'heavy'               # 451-600+ Wh/mi
    UNKNOWN = 'unknown'           # No data


class VehicleCategory(Enum):
    """Broad vehicle category."""
    COMPACT = 'compact'
    SEDAN = 'sedan'
    CROSSOVER = 'crossover'
    SUV = 'suv'
    TRUCK = 'truck'
    UNKNOWN = 'unknown'


class ChargerType(Enum):
    """Charger type classification."""
    L1_SLOW = 'l1_slow'           # 1.4-1.9 kW
    L2_BASIC = 'l2_basic'         # 3.3-6.6 kW
    L2_FAST = 'l2_fast'           # 7.2-11 kW
    L2_HIGH = 'l2_high'           # 11-19.2 kW
    DCFC = 'dcfc'                 # 50+ kW


# Example vehicles by class
EXAMPLE_VEHICLES = {
    VehicleClass.EFFICIENT: [
        'Tesla Model 3 SR+',
        'Hyundai Ioniq 5',
        'Kia EV6',
        'Lucid Air',
        'BMW i4',
    ],
    VehicleClass.STANDARD: [
        'Chevy Bolt EV',
        'Nissan Leaf Plus',
        'VW ID.4',
        'Hyundai Kona EV',
        'Kia Niro EV',
    ],
    VehicleClass.LARGE: [
        'Tesla Model Y',
        'Ford Mustang Mach-E',
        'Rivian R1S',
        'BMW iX',
        'Mercedes EQS SUV',
    ],
    VehicleClass.HEAVY: [
        'Rivian R1T',
        'Ford F-150 Lightning',
        'Tesla Cybertruck',
        'GMC Hummer EV',
        'Older EVs',
    ],
}

# Power consumption estimates by class (kWh per 100 miles)
CLASS_CONSUMPTION = {
    VehicleClass.EFFICIENT: 25.0,
    VehicleClass.STANDARD: 30.0,
    VehicleClass.LARGE: 38.0,
    VehicleClass.HEAVY: 50.0,
    VehicleClass.UNKNOWN: 35.0,
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class VehicleEstimate:
    """Estimated vehicle information from session data."""
    vehicle_class: VehicleClass
    vehicle_category: VehicleCategory
    wh_per_mile: float
    kwh_per_100mi: float
    confidence: float  # 0-1
    example_vehicles: List[str]
    estimated_range_miles: Optional[float] = None
    
    
@dataclass
class SessionVehicleProfile:
    """Extended vehicle profile from session."""
    session_id: str
    vehicle_estimate: VehicleEstimate
    kwh_delivered: float
    kwh_requested: float
    miles_requested: float
    session_duration_hours: float
    avg_power_kw: float
    charger_type: ChargerType


@dataclass
class SiteVehicleDistribution:
    """Vehicle distribution statistics for a charging site."""
    site_id: str
    n_sessions: int
    class_distribution: Dict[str, float]  # Percentage by class
    avg_wh_per_mile: float
    median_kwh_delivered: float
    common_vehicles: List[str]


# =============================================================================
# CAR ESTIMATOR
# =============================================================================

class CarEstimator:
    """
    Estimates vehicle class from ACN session efficiency data.
    """
    
    # WhPerMile thresholds
    EFFICIENT_MAX = 250
    STANDARD_MAX = 350
    LARGE_MAX = 450
    # Above 450 = HEAVY
    
    def __init__(self):
        """Initialize estimator."""
        pass
    
    def estimate_vehicle_class(self, wh_per_mile: float) -> Tuple[VehicleClass, float]:
        """
        Estimate vehicle class from WhPerMile.
        
        Args:
            wh_per_mile: Energy consumption in Wh/mile
            
        Returns:
            Tuple of (VehicleClass, confidence 0-1)
        """
        if wh_per_mile <= 0:
            return VehicleClass.UNKNOWN, 0.0
        
        # Classify
        if wh_per_mile <= self.EFFICIENT_MAX:
            vehicle_class = VehicleClass.EFFICIENT
            # Higher confidence if closer to typical value (220)
            confidence = 1.0 - abs(wh_per_mile - 220) / 100
        elif wh_per_mile <= self.STANDARD_MAX:
            vehicle_class = VehicleClass.STANDARD
            confidence = 1.0 - abs(wh_per_mile - 300) / 100
        elif wh_per_mile <= self.LARGE_MAX:
            vehicle_class = VehicleClass.LARGE
            confidence = 1.0 - abs(wh_per_mile - 400) / 100
        else:
            vehicle_class = VehicleClass.HEAVY
            confidence = 0.8 if wh_per_mile <= 600 else 0.6
        
        confidence = max(0.3, min(1.0, confidence))
        return vehicle_class, confidence
    
    def estimate_category(self, vehicle_class: VehicleClass) -> VehicleCategory:
        """Estimate broad vehicle category from class."""
        mapping = {
            VehicleClass.EFFICIENT: VehicleCategory.SEDAN,
            VehicleClass.STANDARD: VehicleCategory.COMPACT,
            VehicleClass.LARGE: VehicleCategory.CROSSOVER,
            VehicleClass.HEAVY: VehicleCategory.SUV,
            VehicleClass.UNKNOWN: VehicleCategory.UNKNOWN,
        }
        return mapping.get(vehicle_class, VehicleCategory.UNKNOWN)
    
    def estimate_from_session(
        self,
        session: Dict[str, Any],
    ) -> VehicleEstimate:
        """
        Estimate vehicle from ACN session data.
        
        Args:
            session: ACN session dictionary
            
        Returns:
            VehicleEstimate object
        """
        # Try to get WhPerMile from userInputs
        wh_per_mile = 0.0
        
        user_inputs = session.get('userInputs') or []
        if user_inputs and isinstance(user_inputs, list) and len(user_inputs) > 0:
            # Take the first (or average) WhPerMile
            wh_values = [
                ui.get('WhPerMile', 0) 
                for ui in user_inputs 
                if ui.get('WhPerMile', 0) > 0
            ]
            if wh_values:
                wh_per_mile = np.mean(wh_values)
        
        # Classify
        vehicle_class, confidence = self.estimate_vehicle_class(wh_per_mile)
        category = self.estimate_category(vehicle_class)
        
        # Get examples
        examples = EXAMPLE_VEHICLES.get(vehicle_class, [])[:3]
        
        # Estimate range (assume ~70 kWh battery for calculation)
        estimated_range = None
        if wh_per_mile > 0:
            battery_kwh = 70  # Typical EV battery
            estimated_range = (battery_kwh * 1000) / wh_per_mile
        
        return VehicleEstimate(
            vehicle_class=vehicle_class,
            vehicle_category=category,
            wh_per_mile=wh_per_mile,
            kwh_per_100mi=wh_per_mile / 10 if wh_per_mile > 0 else 0,
            confidence=confidence,
            example_vehicles=examples,
            estimated_range_miles=estimated_range,
        )
    
    def get_session_profile(
        self,
        session: Dict[str, Any],
    ) -> SessionVehicleProfile:
        """
        Get full vehicle profile from session.
        
        Args:
            session: ACN session dictionary
            
        Returns:
            SessionVehicleProfile object
        """
        from datetime import datetime
        
        # Get basic session info
        session_id = session.get('sessionID', session.get('_id', 'unknown'))
        kwh_delivered = session.get('kWhDelivered', 0) or 0
        
        # Get requested energy/miles from userInputs
        kwh_requested = 0.0
        miles_requested = 0.0
        user_inputs = session.get('userInputs') or []
        if user_inputs and len(user_inputs) > 0:
            # Use last user input (most recent request)
            last_input = user_inputs[-1]
            kwh_requested = last_input.get('kWhRequested', 0) or 0
            miles_requested = last_input.get('milesRequested', 0) or 0
        
        # Calculate session duration
        connection_time = session.get('connectionTime')
        disconnect_time = session.get('disconnectTime')
        duration_hours = 0.0
        
        if connection_time and disconnect_time:
            try:
                # Parse ACN datetime format
                fmt = '%a, %d %b %Y %H:%M:%S %Z'
                conn_dt = datetime.strptime(connection_time, fmt)
                disc_dt = datetime.strptime(disconnect_time, fmt)
                duration_hours = (disc_dt - conn_dt).total_seconds() / 3600
            except Exception:
                pass
        
        # Calculate average power
        avg_power = kwh_delivered / duration_hours if duration_hours > 0 else 0
        
        # Estimate charger type from power
        if avg_power < 2:
            charger_type = ChargerType.L1_SLOW
        elif avg_power < 7:
            charger_type = ChargerType.L2_BASIC
        elif avg_power < 11:
            charger_type = ChargerType.L2_FAST
        elif avg_power < 20:
            charger_type = ChargerType.L2_HIGH
        else:
            charger_type = ChargerType.DCFC
        
        # Get vehicle estimate
        vehicle_estimate = self.estimate_from_session(session)
        
        return SessionVehicleProfile(
            session_id=session_id,
            vehicle_estimate=vehicle_estimate,
            kwh_delivered=kwh_delivered,
            kwh_requested=kwh_requested,
            miles_requested=miles_requested,
            session_duration_hours=duration_hours,
            avg_power_kw=avg_power,
            charger_type=charger_type,
        )
    
    def analyze_site_distribution(
        self,
        sessions: List[Dict[str, Any]],
        site_id: str = 'unknown',
    ) -> SiteVehicleDistribution:
        """
        Analyze vehicle class distribution for a charging site.
        
        Args:
            sessions: List of ACN session dictionaries
            site_id: Site identifier
            
        Returns:
            SiteVehicleDistribution object
        """
        if not sessions:
            return SiteVehicleDistribution(
                site_id=site_id,
                n_sessions=0,
                class_distribution={},
                avg_wh_per_mile=0,
                median_kwh_delivered=0,
                common_vehicles=[],
            )
        
        # Classify all sessions
        class_counts = {vc.value: 0 for vc in VehicleClass}
        wh_values = []
        kwh_values = []
        
        for session in sessions:
            estimate = self.estimate_from_session(session)
            class_counts[estimate.vehicle_class.value] += 1
            
            if estimate.wh_per_mile > 0:
                wh_values.append(estimate.wh_per_mile)
            
            kwh = session.get('kWhDelivered', 0) or 0
            if kwh > 0:
                kwh_values.append(kwh)
        
        # Calculate distribution percentages
        total = len(sessions)
        class_dist = {k: v / total for k, v in class_counts.items() if v > 0}
        
        # Find most common class for examples
        most_common = max(class_counts, key=class_counts.get)
        common_vehicles = EXAMPLE_VEHICLES.get(VehicleClass(most_common), [])[:5]
        
        return SiteVehicleDistribution(
            site_id=site_id,
            n_sessions=total,
            class_distribution=class_dist,
            avg_wh_per_mile=np.mean(wh_values) if wh_values else 0,
            median_kwh_delivered=np.median(kwh_values) if kwh_values else 0,
            common_vehicles=common_vehicles,
        )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def estimate_session_vehicle(session: Dict[str, Any]) -> VehicleEstimate:
    """
    Quick helper to estimate vehicle from a single session.
    
    Usage:
        session = sessions['_items'][0]
        vehicle = estimate_session_vehicle(session)
    """
    estimator = CarEstimator()
    return estimator.estimate_from_session(session)


def analyze_acn_file(
    json_path: str,
    verbose: bool = True,
) -> SiteVehicleDistribution:
    """
    Analyze vehicle distribution from ACN JSON file.
    
    Usage:
        dist = analyze_acn_file("data/JPL_sessions.json")
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    sessions = data.get('_items', [])
    meta = data.get('_meta', {})
    site_id = meta.get('site', Path(json_path).stem)
    
    estimator = CarEstimator()
    dist = estimator.analyze_site_distribution(sessions, site_id)
    
    if verbose:
        print()
        print("=" * 50)
        print(f"VEHICLE DISTRIBUTION: {site_id.upper()}")
        print("=" * 50)
        print(f"  Sessions analyzed: {dist.n_sessions}")
        print(f"  Avg WhPerMile: {dist.avg_wh_per_mile:.0f}")
        print(f"  Median kWh: {dist.median_kwh_delivered:.1f}")
        print()
        print("  Class distribution:")
        for cls, pct in sorted(dist.class_distribution.items(), key=lambda x: -x[1]):
            print(f"    {cls:12}: {pct*100:5.1f}%")
        print()
        print("  Common vehicles:")
        for v in dist.common_vehicles:
            print(f"    • {v}")
        print("=" * 50)
    
    return dist


# =============================================================================
# POWER PROFILE ESTIMATION
# =============================================================================

def estimate_charging_power(
    vehicle_class: VehicleClass,
    charger_type: ChargerType = ChargerType.L2_BASIC,
) -> float:
    """
    Estimate average charging power for vehicle/charger combo.
    
    Returns:
        Average charging power in kW
    """
    # Max power by class (vehicle limitation)
    vehicle_max = {
        VehicleClass.EFFICIENT: 11.0,    # Many support 11kW
        VehicleClass.STANDARD: 7.7,      # Often limited to 7.7kW
        VehicleClass.LARGE: 11.0,        # Premium vehicles
        VehicleClass.HEAVY: 19.2,        # Trucks often have high charging
        VehicleClass.UNKNOWN: 7.0,
    }
    
    # Max power by charger type
    charger_max = {
        ChargerType.L1_SLOW: 1.4,
        ChargerType.L2_BASIC: 6.6,
        ChargerType.L2_FAST: 11.0,
        ChargerType.L2_HIGH: 19.2,
        ChargerType.DCFC: 150.0,
    }
    
    # Return minimum of vehicle and charger capability
    return min(vehicle_max[vehicle_class], charger_max[charger_type])
