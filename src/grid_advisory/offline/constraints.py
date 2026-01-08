
from dataclasses import dataclass
from .units import V_UNIT, LOADING_UNIT

@dataclass
class VoltageLimits:
    min_pu: float = 0.95
    max_pu: float = 1.05
    unit: str = V_UNIT

@dataclass
class LoadingLimits:
    max_percent: float = 100.0
    unit: str = LOADING_UNIT

# Global default constraints
DEFAULT_VOLTAGE_LIMITS = VoltageLimits()
DEFAULT_LOADING_LIMITS = LoadingLimits()
