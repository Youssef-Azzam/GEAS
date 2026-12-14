"""Building and UPRN load classification heuristics for Phase 3.9 RNM-lite.

Classifies demand-point source data into load classes:
  domestic, mixed, commercial, public_ev, depot, residual

Rules are heuristic (not ground-truth). All outputs carry a caveat.
"""

from __future__ import annotations


import pandas as pd


# Load class labels
LOAD_CLASS_DOMESTIC = "domestic"
LOAD_CLASS_MIXED = "mixed"
LOAD_CLASS_COMMERCIAL = "commercial"
LOAD_CLASS_PUBLIC_EV = "public_ev"
LOAD_CLASS_DEPOT = "depot"
LOAD_CLASS_RESIDUAL = "residual"
LOAD_CLASS_UNKNOWN_REVIEW = "unknown_review"

# Thresholds for heuristic classification
_LARGE_BUILDING_M2 = 1000.0       # >= 1000 m² building area → likely commercial/mixed
_HIGH_UPRN_DENSITY_PER_M2 = 0.01  # >= 0.01 UPRNs/m² → dense, may be commercial block
_MIN_UPRN_FOR_MIXED = 10           # >= 10 UPRNs in large building → mixed review
_COMMERCIAL_KEYWORDS = frozenset([
    "supermarket", "retail", "office", "warehouse", "factory", "hotel",
    "hospital", "school", "university", "station", "airport", "depot",
    "industrial", "commercial", "business", "shopping", "mall",
])


def classify_load_class(
    demand_type: str,
    building_area_m2: float | None = None,
    uprn_count: int | None = None,
    distinctive_name: str | None = None,
    public_ev_proximity_m: float | None = None,
    is_depot: bool = False,
) -> tuple[str, str, float]:
    """Classify a demand point into a load class.

    Returns
    -------
    (load_class, classification_reason, classification_confidence)
    """
    # Hard class from demand type
    if is_depot or demand_type == "depot":
        return LOAD_CLASS_DEPOT, "depot_demand_type", 0.90

    if demand_type == "public_ev":
        return LOAD_CLASS_PUBLIC_EV, "public_ev_demand_type", 0.90

    if demand_type == "residual_area_load":
        return LOAD_CLASS_RESIDUAL, "residual_demand_type", 0.80

    # Name-based commercial heuristic
    if distinctive_name:
        name_lower = str(distinctive_name).lower()
        if any(keyword in name_lower for keyword in _COMMERCIAL_KEYWORDS):
            return LOAD_CLASS_COMMERCIAL, f"distinctive_name_commercial_keyword:{name_lower[:40]}", 0.75

    # Area + density heuristics
    area_m2 = float(building_area_m2) if building_area_m2 is not None else 0.0
    n_uprn = int(uprn_count) if uprn_count is not None else 0

    if area_m2 >= _LARGE_BUILDING_M2:
        if n_uprn >= _MIN_UPRN_FOR_MIXED:
            density = n_uprn / max(1.0, area_m2)
            if density >= _HIGH_UPRN_DENSITY_PER_M2:
                return LOAD_CLASS_COMMERCIAL, "high_uprn_density_large_building", 0.60
            return LOAD_CLASS_MIXED, "large_building_multiple_uprns_review", 0.55
        return LOAD_CLASS_COMMERCIAL, "large_building_single_or_no_uprn", 0.55

    if n_uprn >= _MIN_UPRN_FOR_MIXED and area_m2 >= 200:
        return LOAD_CLASS_MIXED, "medium_building_multiple_uprns", 0.50

    # Default domestic with caveat
    if n_uprn == 0 and area_m2 == 0.0 and distinctive_name is None:
        return LOAD_CLASS_UNKNOWN_REVIEW, "no_data_unknown_review", 0.30
    return LOAD_CLASS_DOMESTIC, "domestic_default_with_caveat", 0.45


def classify_demand_points(
    demand_points: pd.DataFrame,
    buildings_info: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add load_class, classification_reason, classification_confidence columns.

    Parameters
    ----------
    demand_points
        DataFrame with at least demand_point_id, demand_type, building_count,
        uprn_count columns.
    buildings_info
        Optional DataFrame with building_area_m2 keyed by demand_point_id.

    Returns
    -------
    demand_points with three new columns added.
    """
    dp = demand_points.copy()
    area_lookup: dict[str, float] = {}
    if buildings_info is not None and "demand_point_id" in buildings_info.columns:
        area_lookup = buildings_info.set_index("demand_point_id")["building_area_m2"].to_dict()

    classes = []
    reasons = []
    confidences = []
    for row in dp.itertuples(index=False):
        demand_type = str(getattr(row, "demand_type", ""))
        is_depot = demand_type == "depot"
        uprn_n = int(getattr(row, "uprn_count", 0) or 0)
        building_area = area_lookup.get(str(getattr(row, "demand_point_id", "")))
        load_class, reason, conf = classify_load_class(
            demand_type=demand_type,
            building_area_m2=building_area,
            uprn_count=uprn_n,
            is_depot=is_depot,
        )
        classes.append(load_class)
        reasons.append(reason)
        confidences.append(conf)

    dp["load_class"] = classes
    dp["load_class_source"] = ["phase3_9_heuristic"] * len(classes)
    dp["load_class_confidence"] = confidences
    dp["load_class_review_required"] = [
        conf < 0.50 or cls == LOAD_CLASS_UNKNOWN_REVIEW
        for cls, conf in zip(classes, confidences)
    ]
    dp["classification_reason"] = reasons
    dp["classification_confidence"] = confidences
    return dp
