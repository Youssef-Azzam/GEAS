"""Tests for Phase 3.9 load models, ADMD, and reactive power calculations.

Tests:
- Q formula: Q = P * tan(arccos(pf))
- ADMD curve: monotonic decrease, asymptotic behaviour
- EV utilisation/coincidence calculation
- Demand point P/Q non-negative
- Public EV profile sampler
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase3_9.load_models import (
    admd_kw_per_customer,
    commercial_cluster_load,
    domestic_cluster_load,
    mixed_cluster_load,
    public_ev_bus_load,
    q_from_power_factor,
    model_version,
)
from src.phase3_9.load_classification import (
    classify_load_class,
    LOAD_CLASS_DOMESTIC,
    LOAD_CLASS_COMMERCIAL,
    LOAD_CLASS_DEPOT,
    LOAD_CLASS_PUBLIC_EV,
    LOAD_CLASS_UNKNOWN_REVIEW,
)
from src.phase3_9.phase_assignment import (
    assign_phases,
    _hash_phase,
)
from src.phase3_9.power_quality_flags import (
    classify_harmonic_risk,
    add_power_quality_flags,
)


# ---- Q formula tests ----

class TestQFormula:
    def test_q_from_power_factor_unity(self):
        """Q should be 0 at pf=1.0."""
        assert q_from_power_factor(100.0, 1.0) == 0.0

    def test_q_from_power_factor_zero_p(self):
        """Q should be 0 when P is 0."""
        assert q_from_power_factor(0.0, 0.95) == 0.0

    def test_q_from_power_factor_standard(self):
        """Q = P * tan(arccos(0.95)) ≈ P * 0.3287."""
        p = 100.0
        pf = 0.95
        expected = p * math.tan(math.acos(pf))
        result = q_from_power_factor(p, pf)
        assert abs(result - expected) < 0.001

    def test_q_positive_for_positive_p(self):
        """Q must be positive when P > 0 and pf < 1."""
        assert q_from_power_factor(50.0, 0.95) > 0
        assert q_from_power_factor(50.0, 0.99) > 0

    def test_q_negative_p_treated_as_zero(self):
        """Negative P should be clamped to 0."""
        assert q_from_power_factor(-10.0, 0.95) == 0.0


# ---- ADMD curve tests ----

class TestADMDCurve:
    def test_single_customer_equals_p_single(self):
        """ADMD for n=1 should equal p_single_kw."""
        result = admd_kw_per_customer(1, p_single_kw=4.0, p_asymptotic_kw=1.5, tau=12)
        assert abs(result - 4.0) < 0.001

    def test_monotonically_decreasing(self):
        """ADMD per customer should decrease as n increases."""
        values = [
            admd_kw_per_customer(n, 4.0, 1.5, 12) for n in range(1, 101)
        ]
        for i in range(1, len(values)):
            assert values[i] <= values[i - 1] + 1e-6, f"Not decreasing at n={i+1}"

    def test_asymptotic_behaviour(self):
        """ADMD should approach p_asymptotic_kw for large n."""
        result = admd_kw_per_customer(1000, 4.0, 1.5, 12)
        assert abs(result - 1.5) < 0.01

    def test_domestic_cluster_total_increases(self):
        """Total domestic cluster P should increase with n."""
        p1, _ = domestic_cluster_load(1)
        p10, _ = domestic_cluster_load(10)
        p100, _ = domestic_cluster_load(100)
        assert p1 < p10 < p100

    def test_domestic_cluster_has_q(self):
        """Domestic cluster should produce both P and Q."""
        p, q = domestic_cluster_load(10)
        assert p > 0
        assert q > 0


# ---- EV calculations ----

class TestEVCalculations:
    def test_ev_utilisation_coincidence(self):
        """P_ev = capacity * utilisation * coincidence."""
        p, q = public_ev_bus_load(50.0, utilisation_factor=0.08, coincidence_factor=0.35)
        expected_p = 50.0 * 0.08 * 0.35
        assert abs(p - expected_p) < 0.001
        assert q > 0  # pf < 1

    def test_ev_zero_capacity(self):
        """Zero capacity should give zero P/Q."""
        p, q = public_ev_bus_load(0.0)
        assert p == 0.0
        assert q == 0.0


# ---- Commercial/mixed ----

class TestCommercialMixed:
    def test_commercial_diversity(self):
        """Commercial should apply diversity_factor."""
        p, q = commercial_cluster_load(100.0, diversity_factor=0.60)
        assert abs(p - 60.0) < 0.01

    def test_mixed_diversity(self):
        """Mixed should apply diversity_factor."""
        p, q = mixed_cluster_load(100.0, diversity_factor=0.70)
        assert abs(p - 70.0) < 0.01


# ---- Load classification ----

class TestLoadClassification:
    def test_public_ev_classified(self):
        cls, reason, conf = classify_load_class("public_ev")
        assert cls == LOAD_CLASS_PUBLIC_EV

    def test_depot_classified(self):
        cls, reason, conf = classify_load_class("domestic", is_depot=True)
        assert cls == LOAD_CLASS_DEPOT

    def test_large_building_commercial(self):
        cls, reason, conf = classify_load_class(
            "background_cluster", building_area_m2=2000.0, uprn_count=2
        )
        assert cls == LOAD_CLASS_COMMERCIAL

    def test_unknown_review_no_data(self):
        cls, reason, conf = classify_load_class(
            "background_cluster", building_area_m2=0.0, uprn_count=0
        )
        assert cls == LOAD_CLASS_UNKNOWN_REVIEW

    def test_default_domestic_with_some_data(self):
        cls, reason, conf = classify_load_class(
            "background_cluster", building_area_m2=100.0, uprn_count=3
        )
        assert cls == LOAD_CLASS_DOMESTIC


# ---- Phase assignment ----

class TestPhaseAssignment:
    def test_hash_deterministic(self):
        """Same input always gives same phase."""
        assert _hash_phase("test_001") == _hash_phase("test_001")

    def test_hash_distributes(self):
        """100 different IDs should have all 3 phases represented."""
        phases = {_hash_phase(f"demand_{i}") for i in range(100)}
        assert phases == {0, 1, 2}

    def test_assign_phases_dataframe(self):
        """assign_phases should add phase_connection column."""
        df = pd.DataFrame({
            "demand_point_id": ["dp1", "dp2", "dp3"],
            "demand_type": ["domestic", "public_ev", "depot"],
            "p_base_kw": [2.0, 5.0, 100.0],
            "p_ev_capacity_kw": [0.0, 7.4, 200.0],
        })
        result = assign_phases(df)
        assert "phase_connection" in result.columns
        assert "phase_assignment_method" in result.columns
        # Depot should be ABC
        assert result.loc[result["demand_type"] == "depot", "phase_connection"].iloc[0] == "ABC"


# ---- Power quality flags ----

class TestPowerQualityFlags:
    def test_dc_rapid_high(self):
        assert classify_harmonic_risk(50.0, "dc_rapid") == "high"

    def test_large_ev_high(self):
        assert classify_harmonic_risk(50.0) == "high"

    def test_small_ev_low(self):
        assert classify_harmonic_risk(5.0) == "low"

    def test_medium_ev(self):
        assert classify_harmonic_risk(15.0) == "medium"

    def test_add_flags_dataframe(self):
        df = pd.DataFrame({
            "demand_point_id": ["dp1", "dp2"],
            "demand_type": ["domestic", "public_ev"],
            "p_ev_capacity_kw": [0.0, 50.0],
        })
        result = add_power_quality_flags(df)
        assert "harmonic_risk_class" in result.columns
        assert "harmonic_not_yet_validated" in result.columns
        assert result["harmonic_not_yet_validated"].all()


# ---- Model version ----

class TestModelVersion:
    def test_version_string(self):
        v = model_version()
        assert v.startswith("phase3_9")
